"""Retrospective V79 head attribution using explicit gold decisions only after raw forwards."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_scope_v79 import cohort
from audit_grounded_dag_v79 import FRESH_SHA,OPS,plan,numbers,connected,tree,execute_neural,exact_reference
from experiment_queue import atomic


def overrides(logits,gold,width,*,stop=False,pointers=False,operator=False):
    from neural_grounded_dag_v79 import OPS as vocab
    z={k:v.clone() for k,v in logits.items()}
    if stop:
        x=z['stop_logits'][0]
        x.fill_(-100.)
        x[:,0]=100.
        x[len(gold)-1]=x.new_tensor((-100.,100.))
    for t,(op,left,right) in enumerate(gold):
        if pointers:
            for ref,key in ((left,'left_logits'),(right,'right_logits')):
                kind,i=ref; q=i if kind=='raw' else width+i
                if not bool(z['candidate_mask'][0,t,q]):raise ValueError('invalid gold pointer for attribution')
                k=z[key][0,t];k.fill_(-100.);k[q]=100.
        if operator:
            z['operator_logits'][0,t].fill_(-100.);z['operator_logits'][0,t,vocab.index({'add':'+','sub':'-','mul':'*'}[op])]=100.
    return z


def run(a):
    import torch
    from train_neural_grounded_dag_v79 import load_model
    from neural_grounded_dag_v79 import collate,choose
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='synthetic_fresh':
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=FRESH_SHA:raise ValueError('changed independent diagnostic')
        rows=json.loads(b)['items'];scope=dict(fixture_sha256=FRESH_SHA)
    else:rows,scope=cohort()
    model,config=load_model(a.weights)
    if config['arm']!=a.arm or config['seed']!=a.seed:raise ValueError('wrong frozen model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);timing=Counter()
    with torch.inference_mode():
        for r in rows:
            digits=numbers(r['prompt']);x=collate([r['prompt']]);count=len(digits)
            if int(x['num_mask'][0].sum())!=count:raise ValueError('raw numeral count mismatch')
            t=perf_counter()
            out=model(**x,dynamic=True)
            raw=choose(out,num_count=count,allow_same_ref=True)
            stable=model(**x,dynamic=False)
            timing['raw_plus_static']+=perf_counter()-t
            for k in ('left_logits','right_logits','operator_logits','stop_logits'):
                torch.testing.assert_close(out[k],stable[k][:,:out['runtime_steps']],atol=1e-6,rtol=1e-5)
            # Gold is used only for counterfactual *decisions after* both targets-free forwards.
            gold=plan(r['path'],count)
            if gold is None or not connected(gold) or exact_reference(gold,digits)!=r['trace']:raise ValueError('invalid diagnostic reference')
            variants=dict(raw=raw,known_depth=choose(overrides(stable,gold,count,stop=True),num_count=count),
                known_depth_and_operators=choose(overrides(stable,gold,count,stop=True,operator=True),num_count=count),
                known_depth_and_pointers=choose(overrides(stable,gold,count,stop=True,pointers=True),num_count=count),
                oracle_all=choose(overrides(stable,gold,count,stop=True,pointers=True,operator=True),num_count=count))
            for label,z in variants.items():
                p=plan(z['plan'],count) if z['plan'] is not None else None
                y,calls,trace=execute_neural(p,digits,net)
                if label=='oracle_all' and p!=gold:raise ValueError('oracle labels did not produce matched path')
                metrics=dict(rows=1,plan_valid=p is not None,correct_tree=tree(p)==tree(gold),answer_correct=y==r['answer'],
                        trace_correct=trace==r['trace'],real_execution_calls=calls,
                        configured_recurrent_steps=out['runtime_steps'] if label=='raw' else stable['left_logits'].shape[1])
                for key in ('all',f'depth:{len(gold)}'):stats[key+':'+label].update(metrics)
            if raw['plan'] is None:
                stats['raw_refusal_reasons'].update({raw['reason']:1})
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,timing_s=timing,source=scope,arm=a.arm,seed=a.seed,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       scope='Raw dynamic predictions are distinct from offline reference decisions imposed after a static forward. Oracle changes are not fed into latent states. Frozen DigitNet only.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--cohort',choices=('synthetic_fresh','official'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--arm',choices=('conditioned','neutral'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.cohort=='synthetic_fresh' and a.fixture is None:p.error('give predeclared fixture')
    run(a)
