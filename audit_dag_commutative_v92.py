"""Frozen V92 vs V90 canonical checkpoints on authored operand-order contrasts."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from audit_dag_joint_pointers_v90 import compare
from experiment_queue import atomic


def values_tree(p,raw):
    """Offline: structure modulo valid commutativity, compare paraphrased text."""
    if tree(p) is None:return None
    prev=[]
    for op,*refs in p:
        x,y=(('number',raw[i]) if k=='raw' else prev[i] for k,i in refs)
        if op in ('add','mul') and y<x:x,y=y,x
        prev.append((op,x,y))
    return prev[-1]


def run(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    if a.variant=='v92':
        from train_neural_dag_commutative_v92 import load_model,score_row
    else:
        from train_neural_dag_joint_pointers_v90 import load_model,score_row
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official scope changed')
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError('unsealed held fixture')
        rows=json.loads(b)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('held panel count changed')
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);pairs=defaultdict(list)
    with torch.inference_mode():
        preds=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        for r,o in zip(rows,preds,strict=True):
            raw=numbers(r['prompt']);g=plan(r['path'],len(raw));p=plan(o.get('path',o.get('plan')),len(raw))
            if tree(g) is None or exact_reference(g,raw)!=r['trace'] or r['trace'][-1]!=r['answer']:raise ValueError('bad held reference')
            guess,calls,vec=execute_neural(p,raw,net);known,_,_=execute_neural(g,raw,net)
            result=dict(rows=1,valid=int(p is not None),correct_depth=int(p is not None and len(p)==len(g)),
                        answer_correct=int(guess==r['answer']),correct_program=int(tree(p)==tree(g)),
                        known_program_neural_correct=int(known==r['answer']),exact_trace=int(vec==r['trace']),calls=calls)
            for k in ('all','depth:'+str(len(g))):
                stats[k].update(result);stats[k].update(compare(p,g))
            if a.cohort=='fresh':
                k=r.get('pair_id',r.get('pair_key',r.get('pair')))
                if not isinstance(k,str) or len(set(raw))!=len(raw):raise ValueError('invalid paired numeric index')
                pairs[k].append((raw,g,p,guess,r['answer'],result))
    if pairs:
        if len(pairs)!=12 or any(len(v)!=2 for v in pairs.values()):raise ValueError('wrong matched size')
        for u,v in pairs.values():
            if sorted(u[0])!=sorted(v[0]) or u[4]!=v[4] or u[0]==v[0] or values_tree(u[1],u[0])!=values_tree(v[1],v[0]):
                raise ValueError('annotated arithmetic changes under commutative paraphrase')
            p1,p2=values_tree(u[2],u[0]),values_tree(v[2],v[0])
            stats['pairs'].update(dict(pairs=1,both_answers_correct=int(all(x[5]['answer_correct'] for x in (u,v))),
              both_programs_correct=int(all(x[5]['correct_program'] for x in (u,v))),
              equal_connected_program=int(p1 is not None and p1==p2),
              equal_completed_answer=int(u[3] is not None and u[3]==v[3])))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,source=src,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,arm=a.arm,seed=a.seed,variant=a.variant,
      scope='Same dynamic greedy decoder; no target plan or arithmetic fallback in candidate selection.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--variant',choices=('v92','v90'),required=True)
    p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
