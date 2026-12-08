"""V88: same planner and arithmetic, compare isolated lexical IDs to CRC buckets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from experiment_queue import atomic


def run(a):
    import torch
    from train_neural_dag_lexicon_v88 import load_model,score_row
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official scope changed')
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError('held panel changed')
        rows=json.loads(b)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('expected 24 held stories')
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);pairs=defaultdict(list)
    with torch.inference_mode():
        preds=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        for r,pred in zip(rows,preds,strict=True):
            n=numbers(r['prompt']);g=plan(r['path'],len(n));p=plan(pred.get('path',pred.get('plan')),len(n))
            if not 2<=len(n)<=16 or any(not 1<=i<=127 for i in n) or tree(g) is None or exact_reference(g,n)!=r['trace'] or r['answer']!=r['trace'][-1]:
                raise ValueError('bad held reference')
            z,calls,trace=execute_neural(p,n,net);oracle,_,_=execute_neural(g,n,net)
            out=dict(rows=1,depth_correct=int(p is not None and len(p)==len(g)),valid=int(p is not None),
                    exact_program=int(tree(p)==tree(g)),answer_correct=int(z==r['answer']),learned_trace_exact=int(trace==r['trace']),
                    known_program_neural_correct=int(oracle==r['answer']),neural_calls=calls,completed=int(z is not None))
            for group in ('all','depth:'+str(len(g))):stats[group].update(out)
            if a.cohort=='fresh':
                pid=r.get('pair_id',r.get('pair_key',r.get('pair')))
                if not isinstance(pid,str):raise ValueError('missing pair')
                pairs[pid].append((n,g,p,z,r['answer'],out))
    if pairs:
        if len(pairs)!=12 or any(len(v)!=2 for v in pairs.values()):raise ValueError('wrong matched design')
        for u,v in pairs.values():
            if u[0]!=v[0] or u[1]!=v[1] or u[4]!=v[4]:raise ValueError('paraphrases changed mathematical relation')
            stats['pairs'].update(dict(rows=1,both_answers_correct=int(u[5]['answer_correct'] and v[5]['answer_correct']),
              both_programs_correct=int(u[5]['exact_program'] and v[5]['exact_program']),
              same_learned_program=int(tree(u[2]) is not None and tree(u[2])==tree(v[2])),same_completed_answer=int(u[3] is not None and u[3]==v[3])))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,source=src,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,arm=a.arm,seed=a.seed,
      scope='Raw text inference followed by frozen DigitNet; offline reference exact arithmetic is never a fallback.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
