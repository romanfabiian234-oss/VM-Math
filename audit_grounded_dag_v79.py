"""Evaluate raw-text neural DAG generation and frozen learned execution; never an exact fallback."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_scope_v79 import cohort
from audit_final_action_clause_v58 import numbers,CALC
from experiment_queue import atomic

FRESH_SHA='882b5ffe5bdb5b8f8d59f81bcda5bc704c35e68973707cc9cf36c56565b01b11'
OPS={'add':'add','sub':'sub','mul':'mul','+':'add','-':'sub','*':'mul'}
NEURAL={'add':0,'sub':1,'mul':2}


def plan(raw,n):
    """Validate only structural/raw-pointer rules; no correct answer known."""
    if not isinstance(raw,(list,tuple)) or not 2<=len(raw)<=4:
        return None
    normalized=[]
    for k,row in enumerate(raw):
        if not isinstance(row,dict):return None
        op=OPS.get(row.get('op'))
        if op is None:return None
        chosen=[]
        for side in ('left','right'):
            ref=row.get(side)
            if not isinstance(ref,(list,tuple)) or len(ref)!=2:return None
            what,offset=ref
            ceiling={'raw':n,'step':k}.get(what)
            if ceiling is None or type(offset) is not int or not 0<=offset<ceiling:return None
            chosen.append((what,offset))
        normalized.append((op,*chosen))
    return normalized


def connected(p):
    reached=set()
    def visit(k):
        if k in reached:return
        reached.add(k)
        for kind,i in p[k][1:]:
            if kind=='step':visit(i)
    visit(len(p)-1)
    return len(reached)==len(p)


def tree(p):
    if p is None or not connected(p):return None
    v=[]
    for op,*refs in p:
        x,y=(('number',i) if kind=='raw' else v[i] for kind,i in refs)
        if op in ('add','mul') and y<x:x,y=y,x
        v.append((op,x,y))
    return v[-1]


def exact_reference(p,visible):
    trace=[]
    for op,*refs in p:
        x,y=(visible[i] if kind=='raw' else trace[i] for kind,i in refs)
        result=CALC[op](x,y)
        if not 0<=result<=127:raise ValueError('reference outside primary scope')
        trace.append(result)
    return trace


def execute_neural(p,visible,net):
    from audit_neural_plan_execution import calc
    if p is None:return None,0,[]
    trace=[]
    for k,(op,*refs) in enumerate(p):
        x,y=(visible[i] if kind=='raw' else trace[i] for kind,i in refs)
        if not 0<=x<=127 or not 0<=y<=127:return None,k,trace
        z=calc(net,NEURAL[op],x,y,wide=True)
        if z is None or z.denominator!=1 or not 0<=z<=127:return None,k+1,trace
        trace.append(int(z))
    return trace[-1],len(p),trace


def run(a):
    import torch
    from train_neural_grounded_dag_v79 import load_model,score_row
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='synthetic_fresh':
        raw=a.fixture.read_bytes(); seal=sha256(raw).hexdigest()
        if seal!=FRESH_SHA:raise ValueError('held fixture changed')
        source=json.loads(raw)['items']; info=dict(fixture_sha256=seal)
        if len(source)!=24:raise ValueError('wrong held panel size')
    else:
        source,info=cohort()
        if len(source)!=72:raise ValueError('unexpected official TEST screen')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError('different frozen V79 arm')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter)
    ts=Counter()
    with torch.inference_mode():
        # All model outputs generated before consulting private held reference programs/traces.
        raw_predictions=[]
        for row in source:
            t=perf_counter(); y=score_row(model,dict(prompt=row['prompt']))
            ts['raw_generation']+=perf_counter()-t; raw_predictions.append(y)
        for r,z in zip(source,raw_predictions,strict=True):
            positions=numbers(r['prompt'])
            if len(positions)<2 or len(positions)>8 or any(not 0<=i<=127 for i in positions):raise ValueError('wrong numeral scope')
            y=z.get('path',z.get('program')) if isinstance(z,dict) else z
            guess=plan(y,len(positions)); gold=plan(r['path'],len(positions))
            if gold is None or not connected(gold) or exact_reference(gold,positions)!=r['trace'] or r['trace'][-1]!=r['answer']:
                raise ValueError('failed held exact validation')
            t=perf_counter();pred,calls,trace=execute_neural(guess,positions,net);ts['raw_program_execution']+=perf_counter()-t
            t=perf_counter();oracle,oracle_calls,_=execute_neural(gold,positions,net);ts['oracle_program_execution']+=perf_counter()-t
            join=any(b[0]=='step' and d[0]=='step' and b[1]!=d[1] for _,b,d in gold)
            out=dict(rows=1,valid_plan=guess is not None,connected_plan=guess is not None and connected(guess),correct_depth=guess is not None and len(guess)==len(gold),
               first_action_exact=guess is not None and guess[0]==gold[0],structural_tree_correct=tree(guess)==tree(gold),
               learned_answer_correct=pred==r['answer'],learned_trace_exact=trace==r['trace'],learned_completed=pred is not None,
               known_program_neural_correct=oracle==r['answer'],learned_calls=calls,known_program_calls=oracle_calls)
            for k in ('all',f'depth:{len(gold)}','two_prior_join' if join else 'no_two_prior_join',f'physical:{len(positions)}'):
                stats[k].update(out)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,source=info,timing_s=ts,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
     executor_sha256=DIGIT_SHA,arm=a.arm,seed=a.seed,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
     methodology='No known prefix or role is supplied. Predictions are grounded plans; DigitNet arithmetic only, no exact runtime fallback. Reference exact arithmetic is validation/scoring only.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--cohort',choices=('synthetic_fresh','official'),required=True)
    p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    if a.cohort=='synthetic_fresh' and a.fixture is None:p.error('provide the sealed authored fixture')
    run(a)
