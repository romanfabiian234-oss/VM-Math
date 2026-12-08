"""Independent authored contrast and official strict held-out checks for V90."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from experiment_queue import atomic


def ports(op,l,r):
    return tuple(sorted((l,r))) if op in ('add','mul') else (l,r)


def same_ports(a,b):
    _,x,y=a;op,l,r=b
    if op in ('add','mul'):
        return max(int(x==l)+int(y==r),int(y==l)+int(x==r))
    return int(x==l)+int(y==r)


def compare(p,g):
    if p is None:return Counter()
    c=Counter()
    for left,right in zip(p,g):
        n=same_ports(left,right)
        c.update(dict(aligned_slots=1,ordered_op=int(left[0]==right[0]),
                       both_refs=int(n==2),one_ref=int(n==1),no_refs=int(n==0),
                       correct_action=int(n==2 and left[0]==right[0])))
    return c


def run(a, *, model_api=None, shared_numeral_multiset=False):
    import torch
    if model_api is None:
        from train_neural_dag_joint_pointers_v90 import load_model, score_row
    else:
        load_model, score_row = model_api
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official scope changed')
    else:
        data=a.fixture.read_bytes()
        if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('unsealed authored data')
        rows=json.loads(data)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('fresh panel count changed')
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen V90 model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    total=defaultdict(Counter);pairs=defaultdict(list);time=Counter()
    with torch.inference_mode():
        t=perf_counter();preds=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        time['planner']=perf_counter()-t
        for r,z in zip(rows,preds,strict=True):
            n=numbers(r['prompt']);gold=plan(r['path'],len(n));p=plan(z.get('path',z.get('plan')),len(n))
            if not 2<=len(n)<=16 or any(not 1<=x<=127 for x in n) or tree(gold) is None or exact_reference(gold,n)!=r['trace'] or r['answer']!=r['trace'][-1]:
                raise ValueError('bad held reference')
            t=perf_counter();guess,calls,trace=execute_neural(p,n,net);time['raw_executor']+=perf_counter()-t
            control,_,_=execute_neural(gold,n,net)
            out=dict(rows=1,known_actions=len(gold),valid=int(p is not None),correct_depth=int(p is not None and len(p)==len(gold)),
                     answer_correct=int(guess==r['answer']),correct_program=int(tree(p)==tree(gold)),known_program_neural_correct=int(control==r['answer']),
                     exact_trace=int(trace==r['trace']),neural_calls=calls)
            for k in ('all','depth:'+str(len(gold))):
                total[k].update(out);total[k].update(compare(p,gold))
            if a.cohort=='fresh':
                k=r.get('pair_id',r.get('pair_key',r.get('pair')))
                if not isinstance(k,str):raise ValueError('missing pair ID')
                pairs[k].append((n,gold,p,out,r['answer']))
    if pairs:
        if len(pairs)!=12 or any(len(v)!=2 for v in pairs.values()):raise ValueError('unmatched pair count')
        for u,v in pairs.values():
            match=sorted(u[0])==sorted(v[0]) and u[0]!=v[0] if shared_numeral_multiset else u[0]==v[0]
            if not match or u[4]==v[4]:raise ValueError('pair contrast unchanged or numeral mismatch')
            affected=[i for i,(x,y) in enumerate(zip(u[1],v[1],strict=True)) if x[0]!=y[0] or ports(*x)!=ports(*y)]
            if not affected:raise ValueError('pair does not change intended plan')
            usable=all(x[2] is not None and len(x[2])>max(affected) for x in (u,v))
            both=usable and all(all(same_ports(x[2][i],x[1][i])==2 for i in affected) for x in (u,v))
            total['pairs'].update(dict(pairs=1,affected_steps=len(affected),both_ref_switches_correct=int(both),
              both_answers_correct=int(all(x[3]['answer_correct'] for x in (u,v))),
              both_programs_correct=int(all(x[3]['correct_program'] for x in (u,v)))))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=total,timing_s=time,source=src,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,arm=a.arm,seed=a.seed,
      scope='No gold inputs or exact runtime fallback. Pointer comparison licenses commutativity for + and × only.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);run(p.parse_args())
