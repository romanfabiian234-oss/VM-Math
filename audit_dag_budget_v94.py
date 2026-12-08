"""Compare the same neural DAG planner at budget 450 and 1800, no tuning."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from audit_dag_joint_pointers_v90 import compare
from experiment_queue import atomic


def run(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    from train_neural_dag_joint_pointers_v90 import score_row
    if a.variant=='v94':
        from train_neural_dag_budget_v94 import load_model
    else:
        from train_neural_dag_joint_pointers_v90 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official strict scope changed')
    elif a.cohort=='train':
        from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH,SOURCE_SHA256,training_rows
        if sha256(SOURCE_PATH.read_bytes()).hexdigest()!=SOURCE_SHA256:raise ValueError('unpinned TRAIN')
        rows=list(training_rows(source=SOURCE_PATH,limit=127,include_division=False))
        src={'source_sha256':SOURCE_SHA256,'scope':'TRAIN fit diagnostic only, not generalization'}
        if len(rows)!=381:raise ValueError('TRAIN scope changed')
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError('unsealed authored fixture')
        rows=json.loads(b)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('fresh panel count changed')
    m,cfg=load_model(a.weights)
    if cfg['arm']!='active' or cfg['seed']!=a.seed or cfg['steps']!=(1800 if a.variant=='v94' else 450):
        raise ValueError('wrong frozen checkpoint')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);timer=Counter()
    with torch.inference_mode():
        t=perf_counter(); preds=[score_row(m,dict(prompt=r['prompt'])) for r in rows];timer['planner_s']=perf_counter()-t
        for r,z in zip(rows,preds,strict=True):
            n=numbers(r['prompt']);g=plan(r['path'],len(n));p=plan(z.get('path',z.get('plan')),len(n))
            if tree(g) is None or exact_reference(g,n)!=r['trace'] or r['answer']!=r['trace'][-1]:raise ValueError('bad reference')
            t=perf_counter();pred,calls,vec=execute_neural(p,n,net);timer['executor_s']+=perf_counter()-t
            known,_,_=execute_neural(g,n,net)
            out=dict(rows=1,valid=int(p is not None),correct_depth=int(p is not None and len(p)==len(g)),
                        answer_correct=int(pred==r['answer']),correct_program=int(tree(p)==tree(g)),
                        known_program_neural_correct=int(known==r['answer']),exact_trace=int(vec==r['trace']),calls=calls)
            for k in ('all','depth:'+str(len(g))):
                stats[k].update(out);stats[k].update(compare(p,g))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,source=src,timing_s=timer,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,seed=a.seed,variant=a.variant,
      scope='Exact same frozen neuronal executor; supplied only raw text. TRAIN is diagnostic and separate from held.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('train','fresh','official'),required=True)
    p.add_argument('--variant',choices=('v90','v94'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
