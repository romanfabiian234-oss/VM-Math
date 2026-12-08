"""Frozen within-story posterior swaps; no gold target participates in intervention."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import numbers,grade
from experiment_queue import atomic

PANEL="095d18022010a18c25840aa7459b0d7ae98ae6b7045a4ba4540304ff0ae7c82c"
CAVEAT_ID="v73-10"


def interventions(model,x):
    import torch
    t=x['num_mask']
    if t.shape[0]!=2 or not torch.equal(t[0],t[1]):
        raise ValueError('both twins must share the actual physical scope')
    seen=[]
    h=model.role_to_pointer.register_forward_pre_hook(lambda _,v:seen.append(v[0].detach().clone()))
    try:a=model(**x)
    finally:h.remove()
    if len(seen)!=1:raise ValueError('incorrect role pointer use')
    def with_hook(fn):
        h=model.role_to_pointer.register_forward_pre_hook(lambda _,v:(fn(v[0]),))
        try:return model(**x)
        finally:h.remove()
    zero=with_hook(torch.zeros_like)
    crossed=with_hook(lambda v:seen[0].flip((0,)))
    support=t
    for twin in (zero,crossed):
        torch.testing.assert_close(twin['event_role_logits'],a['event_role_logits'],rtol=0,atol=0)
    # Check the perturbation alters only its specified additive component.
    original_delta=(a['pointer_logits']-zero['pointer_logits']).masked_fill(~support,0)
    new_delta=(crossed['pointer_logits']-zero['pointer_logits']).masked_fill(~support,0)
    torch.testing.assert_close(new_delta,original_delta.flip((0,)),rtol=1e-4,atol=2e-6)
    return dict(raw=a,zero_role=zero,crossed_posterior=crossed),seen[0]


def run(a):
    import torch
    from neural_event_decision_roles_v73 import collate,OPS
    from train_neural_event_decision_roles_v73 import load_model
    c,w=process_time(),perf_counter()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    b=a.fixture.read_bytes()
    if sha256(b).hexdigest()!=PANEL:raise ValueError('changed sealed V73 source')
    rows=json.loads(b)['items'];g=defaultdict(list)
    for r in rows:g[r['pair_id']].append(r)
    if len(g)!=12 or any(len(p)!=2 for p in g.values()) or CAVEAT_ID not in g:
        raise ValueError('wrong held scope')
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen arm')
    output=defaultdict(Counter);margins=defaultdict(Counter);roles=Counter()
    with torch.inference_mode():
        for gid,items in g.items():
            raw=[dict(prompt=r['prompt'],prefix_value=r['prefix_value']) for r in items]
            if numbers(raw[0]['prompt'])!=numbers(raw[1]['prompt']) or raw[0]['prefix_value']!=raw[1]['prefix_value']:
                raise ValueError('posterior donation would cross story scope')
            x,_=collate(raw,arm='full')
            zs,role=interventions(model,x)
            # Gold labels are used only now, after the three frozen forwards.
            i,j=[r['final_number_index'] for r in items]
            if i==j:raise ValueError('twins do not change true pointer')
            subset=('all',) if gid==CAVEAT_ID else ('all','independently_reviewed_11')
            delta=float((role[0,x['num_mask'][0]]-role[1,x['num_mask'][1]]).abs().mean())
            for k in subset:roles.update({k+':pairs':1,k+':mean_absolute_query_difference_sum':delta})
            v={}
            for mode,z in zs.items():
                p=z['pointer_logits']
                ptr=p.argmax(1).tolist();ops=[OPS[i] for i in z['operation_logits'].argmax(1).tolist()]
                sides=[bool(i) for i in z['prefix_side_logits'].argmax(1).tolist()]
                y={(r['prompt'],r['prefix_value']):dict(final_number_index=val,operation=op,prefix_is_left=side)
                    for r,val,op,side in zip(items,ptr,ops,sides,strict=True)}
                metrics=grade(items,lambda r:y[r['prompt'],r['prefix_value']],False)['all']
                mm=float(((p[0,i]-p[0,j])+(p[1,j]-p[1,i]))/2)
                v[mode]=mm
                for k in subset:
                    output[k+':'+mode].update(metrics)
                    margins[k+':'+mode].update(pairs=1,paired_logit_margin_sum=mm,both_pointers=ptr==[i,j],
                      both_actions=metrics['semantically_exact']==2,switched=ptr[0]!=ptr[1])
            mediated=(v['raw']-v['zero_role'])
            if abs((v['raw']-v['crossed_posterior'])-2*mediated)>6e-6:
                raise ValueError('paired donor-sign identity failed')
            for k in subset:margins[k+':mediator'].update(pairs=1,raw_minus_zero_sum=mediated,
                absolute_raw_minus_zero_sum=abs(mediated),raw_minus_crossed_sum=v['raw']-v['crossed_posterior'])
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results={'action_metrics':output,'margins':margins,'role_variation':roles},
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),fixture_sha256=PANEL,
      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      scope="same-body frozen causal probe; exact oracle prefix identical in all arms; caveat-only sensitivity preserves primary 12 pairs"))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
