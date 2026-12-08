"""Score frozen DAG decoders on exact arithmetic twins with reordered fact blocks."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_scope_v79 import cohort
from audit_grounded_dag_v79 import FRESH_SHA,plan,numbers,connected,tree,execute_neural,exact_reference
from experiment_queue import atomic

TOPO_SHA='4522c14a740ccddd26f8dc9d11e9292c780e20c7df2a4c0917e8e13ec7b597a7'


def value_tree(p,nums):
    if p is None or not connected(p):return None
    memo=[]
    for op,*source in p:
        a,b=(('number',nums[i]) if kind=='raw' else memo[i] for kind,i in source)
        if op in ('add','mul') and b<a:a,b=b,a
        memo.append((op,a,b))
    return memo[-1]


def run(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.variant=='v81':
        from train_neural_topology_marginal_v81 import load_model,score_row
    else:
        from train_neural_grounded_dag_v79 import load_model,score_row
    if a.cohort=='official':
        rows,identity=cohort()
        if len(rows)!=72:raise ValueError('changed external scope')
    else:
        raw=a.fixture.read_bytes();sha=sha256(raw).hexdigest()
        expect=TOPO_SHA if a.cohort=='paired' else FRESH_SHA
        if sha!=expect:raise ValueError('wrong held scope')
        rows=json.loads(raw)['items'];identity=dict(fixture_sha256=sha)
        if len(rows)!=24:raise ValueError('changed authored scope')
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('different frozen trial')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    counts=defaultdict(Counter);group=defaultdict(list)
    with torch.inference_mode():
        pred=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        for row,out in zip(rows,pred,strict=True):
            n=numbers(row['prompt']);gold=plan(row['path'],len(n))
            if gold is None or not connected(gold) or exact_reference(gold,n)!=row['trace']:raise ValueError('invalid withheld proof')
            g=plan(out.get('path',out.get('plan')),len(n))
            answer,calls,trace=execute_neural(g,n,net)
            oracle,_,_=execute_neural(gold,n,net)
            structural=tree(g)==tree(gold)
            stats=dict(rows=1,learned_answer_correct=answer==row['answer'],valid_program=g is not None,
                correct_depth=g is not None and len(gold)==len(g),correct_program=structural,learned_trace_exact=trace==row['trace'],
                known_program_neural_correct=oracle==row['answer'],neural_calls=calls)
            for k in ('all',f'depth:{len(gold)}','two_prior_join' if any(u[0]==v[0]=='step' and u[1]!=v[1] for _,u,v in gold) else 'no_two_prior_join'):
                counts[k].update(stats)
            if a.cohort=='paired':
                group[row['pair_id']].append((row,n,g,gold,stats))
    if a.cohort=='paired':
        if len(group)!=12 or any(len(v)!=2 for v in group.values()):raise ValueError('not twelve paired parents')
        for (x,y) in group.values():
            a0,a1=x[0],y[0]
            if (a0['prompt']==a1['prompt'] or sorted(x[1])!=sorted(y[1]) or a0['answer']!=a1['answer']
                or value_tree(x[3],x[1])!=value_tree(y[3],y[1])):
                raise ValueError('paired raw fact order changed arithmetic semantics')
            f,t=(value_tree(p[2],p[1]) for p in (x,y))
            counts['twins'].update(pairs=1,both_learned_answers=x[4]['learned_answer_correct'] and y[4]['learned_answer_correct'],
               both_structural=x[4]['correct_program'] and y[4]['correct_program'],
               same_connected_value_program=f is not None and f==t,
               both_emit_valid=x[4]['valid_program'] and y[4]['valid_program'])
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,source=identity,seed=a.seed,arm=a.arm,variant=a.variant,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope='no oracle prefix, role, answer or depth in neural raw decoding; both-stage output learned only; fact-order pairs validated offline'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--cohort',choices=('paired','prior','official'),required=True)
    p.add_argument('--variant',choices=('v81','v79'),required=True);p.add_argument('--arm',choices=('active','detached','conditioned','neutral'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.cohort!='official' and a.fixture is None:p.error('provide frozen raw evaluation fixture')
    run(a)
