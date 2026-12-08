"""Compare new dynamic DAG text planners on existing offline ASDiv methodology."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_dag_joint_pointers_v90 import compare
from vm_asdiv_strict_two_step_evaluation import feasibility
from neural_transfer_story import tokenize
from experiment_queue import atomic

TRAINERS={'v79':'train_neural_grounded_dag_v79','v88':'train_neural_dag_lexicon_v88',
          'v90':'train_neural_dag_joint_pointers_v90','v92':'train_neural_dag_commutative_v92','v94':'train_neural_dag_budget_v94'}


def run(a, *, score_override=None, outcome_note=None):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter(); t=perf_counter()
    scope,rows=feasibility()
    if len(rows)!=180:raise ValueError('previous sealed ASDiv scope changed')
    timing={'scope_wall_s':perf_counter()-t}
    mod=import_module(TRAINERS[a.variant]);m,cfg=mod.load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA);stats=defaultdict(Counter)
    score=mod.score_row if score_override is None else score_override
    neural_time=0
    with torch.inference_mode():
        t=perf_counter(); pred=[score(m,dict(prompt=r['text'])) for r in rows];timing['planner_wall_s']=perf_counter()-t
        for r,out in zip(rows,pred,strict=True):
            i,p,j,q,k=r['plan'];values=numbers(r['text'])
            words,positions,*_=tokenize(r['text'])
            if len(values)!=3 or positions!=r['numeric_token_indices'] or tuple(int(words[i]) for i in positions)!=tuple(values):
                raise ValueError('physical/source tokenizer mismatch')
            g=plan([dict(op=p,left=('raw',i),right=('raw',j)),dict(op=q,left=('step',0),right=('raw',k))],len(values))
            path=plan(out.get('path',out.get('plan')),len(values))
            if tree(g) is None or exact_reference(g,values)!=[r['intermediate'],r['answer']]:
                raise ValueError('malformed external annotations')
            t=perf_counter();z,calls,trace=execute_neural(path,values,net);neural_time+=perf_counter()-t
            known,_,_=execute_neural(g,values,net)
            record=dict(rows=1,valid=int(path is not None),correct_depth=int(path is not None and len(path)==2),answered=int(z is not None),
                connected=int(tree(path) is not None),exact_program=int(tree(path)==tree(g)),answer_correct=int(z==r['answer']),
                trace_correct=int(trace==[r['intermediate'],r['answer']]),known_program_neural_correct=int(known==r['answer']),calls=calls)
            for s in ('all','op_pair:'+p+q,'last:'+q):
                stats[s].update(record);stats[s].update(compare(path,g))
    timing['inferred_plan_executor_s']=neural_time
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,timing=timing,source=scope,variant=a.variant,arm=a.arm,seed=a.seed,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      outcome_note=outcome_note or 'Raw dynamic model STOP, no permitted reference depth supplied.',
      scope='Aggregate non-commercial offline eval only. This ASDiv slice was previously used for V32; these models carry only GSM8K TRAIN. Raw strings, rows and annotations are not redistributed.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--variant',choices=tuple(TRAINERS),required=True);p.add_argument('--arm',required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
