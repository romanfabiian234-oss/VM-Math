"""Measure two different mathematical goals on the same observed story."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_feasible_depth_v39 import legal_cap
from audit_mixed_depth_v30 import semantically_equal,replay
from experiment_queue import atomic


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic
    if a.version==54:
        from train_neural_goal_coreference_v54 import load_model
    elif a.version==52:
        from train_neural_goal_conditioned_roles_v52 import load_model
    else:
        from train_neural_same_body_goal_contrast_v51 import load_model
    from neural_same_body_goal_contrast_v51 import goal_contrast_loss
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    rows=json.loads(raw)['rows']
    if not 36<=len(rows)<=40 or len({r['id'] for r in rows})!=len(rows):raise ValueError('wrong scope')
    net,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('seed mismatch')
    math=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter);pairs=defaultdict(list)
    with torch.inference_mode():
        for r in rows:
            text=r['text'];nums=list(map(int,re.findall(r'[0-9]+',text)))
            b=collate([text]);n=int(b['num_mask'].sum())
            if n!=len(nums) or not 3<=n<=5:raise ValueError('improper visible physical inventory')
            m={}
            for variant in ('dynamic','fixed2_diagnostic'):
                def gate(_,args,x):
                    return legal_cap(x,n if variant=='dynamic' else 3)
                h=net.depth.register_forward_hook(gate)
                try:y=net(**b,dynamic=True)
                finally:h.remove()
                guess=choose_dynamic(y,num_count=n);plan=guess['plan']
                m[variant]=(guess,execute_learned(math,nums,plan))
            gold=r['plan'];ans=r['answer']
            if len(gold)!=5 or replay(gold,nums)[-1]!=ans:raise ValueError('invalid verified reference')
            for variant,(g,response) in m.items():
                p=g['plan'];v=dict(rows=1,depth2=g['predicted_depth']==2,plan_equiv=semantically_equal(p,gold),
                                   neural_correct=response['status']=='ok' and response['answer']==ans,actual_steps=g['actual_steps'])
                counts[variant].update(v)
                counts[f"{variant}:{r.get('family','prior')}"].update(v)
                if not a.prior:pairs[r['parent']].append((variant,p,v,nums,r))
        if not a.prior:
            if len(pairs)*2!=len(rows):raise ValueError('missing parents')
            for p in pairs.values():
                grouped=defaultdict(list)
                for h in p:grouped[h[0]].append(h)
                if set(grouped)!={'dynamic','fixed2_diagnostic'} or any(len(g)!=2 for g in grouped.values()):
                    raise ValueError('bad paired prediction inventory')
                for key,items in grouped.items():
                    u,v=items
                    tx=[x[4]['text'] for x in items]
                    bs=[t.rsplit('. ',1)[0]+'.' for t in tx]
                    goals=[t.rsplit('. ',1)[-1] for t in tx]
                    if (bs[0]!=bs[1] or goals[0]==goals[1] or any(re.search(r'[0-9]',q) for q in goals) or
                        u[3]!=v[3] or u[4]['answer']==v[4]['answer'] or
                        any(sha256(body.encode()).hexdigest()!=j[4]['body_sha256'] for body,j in zip(bs,items,strict=True))):
                        raise ValueError('not a genuine identical-body different-goal pair')
                    counts[key].update(pairs=1,pair_model_changed_plan=u[1]!=v[1],
                       pair_both_plans=u[2]['plan_equiv'] and v[2]['plan_equiv'],
                       pair_both_answers=u[2]['neural_correct'] and v[2]['neural_correct'])
                    if key=='fixed2_diagnostic':
                        b=collate(tx);o=net(**b)
                        _,receipt=goal_contrast_loss(o,[u[4]['plan'],v[4]['plan']],b['num_mask'])
                        counts['both_goals_offline_likelihood'].update({k:receipt[k] for k in
                             ('pairs','directions','both_outrank','directions_outrank','both_at_margin','directions_at_margin')})
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,scope='prior original fixed two-op' if a.prior else 'independent same-body goal contrasts',
      fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      methodology='learned only, raw and fixed depth distinguished; true trace preferences examined only after all raw paired answers'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--prior',action='store_true')
    p.add_argument('--version',type=int,choices=(51,52,54),default=51)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
