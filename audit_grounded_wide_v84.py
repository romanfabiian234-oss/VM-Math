"""V84 broader verified arithmetic range evaluation; no exact fallback in the model path."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_grounded_dag_scope_v79 import read,norm,TEST,SOURCE_PATH,SOURCE_SHA256,TEST_SHA256,SOURCE_COMMIT
from vm_gsm8k_grounded_dag_v79 import screen
from audit_grounded_dag_v79 import plan,tree,connected,numbers,CALC,NEURAL
from experiment_queue import atomic

BOUND=511


def scope(source=SOURCE_PATH,test=TEST):
    c=process_time()
    t=read(source,SOURCE_SHA256,7473);b=read(test,TEST_SHA256,1319)
    plain={norm(r['question']) for r in t};templ={norm(r['question'],True) for r in t}
    seen=set();good=[];why=Counter();depth=Counter()
    for row,r in enumerate(b):
        text=r['question'];key=norm(text);masked=norm(text,True)
        if key in plain or masked in templ:why['possible_train_dup']+=1;continue
        if key in seen:why['test_repeat']+=1;continue
        seen.add(key)
        problem,z=screen(r,row)
        if z is None:why[problem]+=1;continue
        n=[int(text[i:j]) for i,j in z['numeric_char_spans']]
        high=max([*n,*z['trace']])
        if high<=127:why['inside_prior_range']+=1;continue
        if high>BOUND:why['outside_max_bound']+=1;continue
        if any(a['op']=='/' for a in z['path']):why['division_not_in_model']+=1;continue
        z['id']=f'gsm8k-test-{row}'
        z['provenance']['split']='test'; good.append(z);depth[len(z['path'])]+=1
    if len(good)+sum(why.values())!=len(b):raise ValueError('scope count mismatch')
    digest=lambda x:sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    return good,dict(results=dict(rows=len(good),by_depth=depth,rejected=why),
       target_sha256=digest([(r['id'],r['path'],r['trace']) for r in good]),text_sha256=digest([r['prompt'] for r in good]),
       source_commit=SOURCE_COMMIT,train_sha256=SOURCE_SHA256,test_sha256=TEST_SHA256,cpu_seconds=process_time()-c,
       scope='Official TEST only: exact visible/causal annotations, no division, actual maximum 128..511. Exact/digit-masked source dedup only; no raw output.')


def replay(p,n,neural=None):
    """A separately labelled local exact verifier, or learned execution, never a mixed path."""
    if p is None:return None,0,[]
    if neural is not None:
        from audit_neural_plan_execution import calc
    trace=[]
    for k,(op,*refs) in enumerate(p):
        a,b=(n[i] if kind=='raw' else trace[i] for kind,i in refs)
        if not 0<=a<=BOUND or not 0<=b<=BOUND:return None,k,trace
        if neural is None:z=CALC[op](a,b)
        else:
            res=calc(neural,NEURAL[op],a,b,wide=True)
            z=int(res) if res is not None and res.denominator==1 else None
        if z is None or not 0<=z<=BOUND:return None,k+1,trace
        trace.append(z)
    return trace[-1],len(trace),trace


def run(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official_wide':
        rows,proof=scope()
    elif a.cohort=='official_narrow':
        from audit_grounded_dag_scope_v79 import cohort
        rows,proof=cohort()
    else:
        raw=a.fixture.read_bytes();h=sha256(raw).hexdigest()
        if h!=a.fixture_sha:raise ValueError('held file not pinned')
        rows=json.loads(raw)['items'];proof={'fixture_sha256':h}
    if a.variant=='v84':
        from train_neural_dag_wider_v84 import load_model,score_row
    else:
        from train_neural_grounded_dag_v79 import load_model,score_row
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    reports=defaultdict(Counter)
    with torch.inference_mode():
        raw_plan=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        for r,out in zip(rows,raw_plan,strict=True):
            digits=numbers(r['prompt'])
            gold=plan(r['path'],len(digits));p=plan(out.get('path',out.get('plan')),len(digits))
            if gold is None or not connected(gold) or replay(gold,digits)[2]!=r['trace']:raise ValueError('bad exact reference')
            ans,steps,ev=replay(p,digits,net);oracle,_,_=replay(gold,digits,net)
            hi=max([*digits,*r['trace']])
            if (a.cohort!='official_narrow' and not 128<=hi<=511) or (a.cohort=='official_narrow' and hi>127):raise ValueError('range cohort changed')
            res=dict(rows=1,valid_program=p is not None,correct_depth=p is not None and len(p)==len(gold),
                correct_program=tree(p)==tree(gold),learned_answer_correct=ans==r['answer'],
                known_program_neural_correct=oracle==r['answer'],neural_calls=steps)
            for k in ('all',f'depth:{len(gold)}','intermediate_above_127' if max(r['trace'])>127 else 'only_visible_above_127_or_low'):
                reports[k].update(res)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=reports,source=proof,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
      executor_sha256=DIGIT_SHA,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,arm=a.arm,seed=a.seed,
      scope='Dynamic raw plans and frozen learned arithmetic only. The exact evaluator checks references, no oracle is supplied in model generation.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--scope-only',action='store_true')
    for k in ('out','fixture','weights'):p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('official_wide','official_narrow','synthetic_wide'))
    p.add_argument('--seed',type=int,choices=(37,83));p.add_argument('--variant',choices=('v79','v84'))
    p.add_argument('--arm',choices=('narrow','wide','neutral'));p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.scope_only:
        if a.out.exists():raise FileExistsError(a.out)
        a.out.parent.mkdir(parents=True,exist_ok=True);atomic(a.out,scope()[1])
    else:run(a)
