"""Frozen V79 diagnosis: exact connected search at greedy or all depths."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_v79 import OPS as NORM,plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from experiment_queue import atomic
from neural_dag_connected_decode_v89 import connected_best


def run(a):
    import torch
    from neural_grounded_dag_v79 import choose,collate,OPS,MAX_STEPS
    from train_neural_grounded_dag_v79 import load_model
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official strict scope changed')
    else:
        bb=a.fixture.read_bytes()
        if sha256(bb).hexdigest()!=a.fixture_sha:raise ValueError('unsealed held')
        rows=json.loads(bb)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('wrong held panel count')
    m,cfg=load_model(a.weights)
    if cfg['arm']!='neutral' or cfg['seed']!=a.seed:raise ValueError('wrong frozen V79 checkpoint')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);timing=Counter();groups=Counter()
    with torch.inference_mode():
        predictions=[]
        for r in rows:
            data=collate([r['prompt']]);n=int(data['num_mask'].sum())
            t=perf_counter(); dyn=m(**data,dynamic=True);p=plan(choose(dyn,n)['plan'],n)
            timing['greedy_planner_s']+=perf_counter()-t
            t=perf_counter(); z=m(**data,dynamic=False)
            timing['static_planner_s']+=perf_counter()-t
            t=perf_counter()
            mask=z['candidate_mask'][0];raw=mask.shape[1]-MAX_STEPS
            ref=lambda i:('raw',i) if i<raw else ('step',i-raw)
            ll,rr,oo,ss=(z[k+'_logits'][0].log_softmax(-1).tolist() for k in ('left','right','operator','stop'))
            actions=[]
            for step in range(MAX_STEPS):
                ids=mask[step].nonzero().flatten().tolist()
                actions.append([(ll[step][i]+rr[step][j]+oo[step][k], (NORM[op],ref(i),ref(j)))
                   for i,j,(k,op) in product(ids,ids,enumerate(OPS))])
            timing['shared_action_build_s']+=perf_counter()-t
            t=perf_counter(); fixed=connected_best(actions,ss,(len(p),)) if p else None
            timing['exact_at_greedy_depth_s']+=perf_counter()-t
            t=perf_counter(); any_depth=connected_best(actions,ss,(2,3,4))
            timing['exact_all_depths_s']+=perf_counter()-t
            groups['raw_joint_proposals']+=sum(len(x) for x in actions)
            groups['retained_dependency_groups']+=any_depth.retained_groups if any_depth else 0
            predictions.append(dict(greedy=p,exact_same_depth=fixed.path if fixed else None,exact_any_depth=any_depth.path if any_depth else None))
        for r,ps in zip(rows,predictions,strict=True):
            n=numbers(r['prompt']); gold=plan(r['path'],len(n));k=tree(gold)
            if k is None or exact_reference(gold,n)!=r['trace'] or r['answer']!=r['trace'][-1]:raise ValueError('bad gold')
            for label,p in ps.items():
                t=perf_counter();pkey=tree(p)
                answer,calls,trace=execute_neural(p,n,net)
                timing[label+'_executor_s']+=perf_counter()-t
                stats[label].update(dict(rows=1,valid=int(p is not None),connected=int(pkey is not None),depth_correct=int(p is not None and len(p)==len(gold)),
                    exact_program=int(pkey==k),answer_correct=int(answer==r['answer']),exact_trace=int(trace==r['trace']),calls=calls))
                if label!='greedy':
                    stats[label]['changed_program']+=p != (tuple(ps['greedy']) if ps['greedy'] else None)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,groups=groups,timing=timing,source=src,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,seed=a.seed,
      scope='Frozen model dynamic greedy vs exact factorized connected program, optionally changing depth. No gold labels, exact arithmetic or values used to choose programs.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('out','weights','fixture'):
        p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
