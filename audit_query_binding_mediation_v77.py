"""Cross only the learned goal posterior, preserving text and candidate role posteriors."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_query_bound_event_v76 import SEALS
from audit_final_action_clause_v58 import grade,numbers
from experiment_queue import atomic


def forward_triplet(model,x):
    import torch
    old=[]
    h=model.goal_role.register_forward_hook(lambda _,i,o: old.append(o.detach().clone()))
    try:raw=model(**x)
    finally:h.remove()
    if len(old)!=1 or old[0].shape!=(2,3):raise ValueError('invalid goal forward capture')
    zero=model.role_binding.register_forward_hook(lambda _,i,o:torch.zeros_like(o))
    try:no_bound=model(**x)
    finally:zero.remove()
    swap=model.goal_role.register_forward_hook(lambda _,i,o:old[0].flip((0,)))
    try:crossed=model(**x)
    finally:swap.remove()
    for other in (crossed,no_bound):
        torch.testing.assert_close(raw['event_role_logits'],other['event_role_logits'],rtol=0,atol=0)
    torch.testing.assert_close(crossed['goal_role_logits'],old[0].flip((0,)),rtol=0,atol=0)
    t=x['num_mask']
    posterior=raw['event_role_logits'].softmax(-1)
    for o in (raw,crossed):
        expected=model.binding_correction(posterior,o['goal_role_logits'].softmax(-1),t)*model.bound_weight
        delta=(o['pointer_logits']-no_bound['pointer_logits']).masked_fill(~t,0.)
        torch.testing.assert_close(delta,expected,rtol=1e-4,atol=2e-6)
    return raw,no_bound,crossed


def run(a):
    import torch
    from neural_query_bound_event_roles_v76 import collate,OPS
    from train_neural_query_bound_event_roles_v76 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen trial')
    result={}
    with torch.inference_mode():
        for kind,f in (('fresh',a.fresh),('prior',a.prior)):
            b=f.read_bytes()
            if sha256(b).hexdigest()!=SEALS[kind]:raise ValueError('scope altered')
            rows=json.loads(b)['items'];pairs=defaultdict(list)
            for r in rows:pairs[r['pair_id']].append(r)
            if len(pairs)!=12 or any(len(p)!=2 for p in pairs.values()):raise ValueError('wrong paired inventory')
            summary=defaultdict(Counter)
            for people in pairs.values():
                x=[dict(prompt=r['prompt'],prefix_value=r['prefix_value']) for r in people]
                if numbers(x[0]['prompt'])!=numbers(x[1]['prompt']) or x[0]['prefix_value']!=x[1]['prefix_value']:
                    raise ValueError('no cross-context interventions')
                batch,_=collate(x)
                modes=forward_triplet(model,batch)
                i,j=[r['final_number_index'] for r in people]
                for mode,z in zip(('raw','zero_bind','crossed_goal'),modes,strict=True):
                    p=z['pointer_logits'];ptr=p.argmax(1).tolist()
                    pred=[dict(final_number_index=pi,operation=OPS[oi],prefix_is_left=bool(si)) for pi,oi,si in
                          zip(ptr,z['operation_logits'].argmax(1).tolist(),z['prefix_side_logits'].argmax(1).tolist(),strict=True)]
                    ix={(r['prompt'],r['prefix_value']):o for r,o in zip(people,pred,strict=True)}
                    outcome=grade(people,lambda r:ix[(r['prompt'],r['prefix_value'])],False)['all']
                    summary[mode].update(pairs=1,both_correct_pointer=ptr==[i,j],both_correct_action=outcome['semantically_exact']==2,
                      action_correct_total=outcome['semantically_exact'],switch_pointer=ptr[0]!=ptr[1],
                      paired_margin_sum=float(((p[0,i]-p[0,j])+(p[1,j]-p[1,i]))/2))
            result[kind]=summary
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,
      wall_seconds=perf_counter()-w,description='Same raw story and exact supplied prefix; goal posterior crossed only, full forward and exact additive contribution verified. No gold in intervention.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fresh','prior'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
