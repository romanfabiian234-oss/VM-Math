"""Fixed frozen-plan test: literal branch names versus equivalent descriptions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_feasible_depth_v39 import legal_cap
from audit_mixed_depth_v30 import semantically_equal,replay
from experiment_queue import atomic


def words(text):
    return set(re.findall("[A-Za-z]+",text.lower()))


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic
    if a.version==54:
        from train_neural_goal_coreference_v54 import load_model
    else:
        from train_neural_goal_conditioned_roles_v52 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('wrong independent panel')
    rows=json.loads(data)['rows']
    if len(rows)!=40 or len({q['id'] for q in rows})!=40:raise ValueError('not the predeclared forty')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('wrong model seed')
    executor=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter);by=defaultdict(list)
    with torch.inference_mode():
        for row in rows:
            txt=row['text']; nums=list(map(int,re.findall(r'[0-9]+',txt)))
            b=collate([txt]); n=int(b['num_mask'].sum())
            if n!=len(nums) or not 4<=n<=5:raise ValueError('unexpected physical inventory')
            observed={}
            for mode in ('dynamic','fixed2_diagnostic'):
                h=model.depth.register_forward_hook(lambda _,args,z:legal_cap(z,3)) if mode!='dynamic' else None
                try:o=model(**b,dynamic=True)
                finally:
                    if h is not None:h.remove()
                p=choose_dynamic(o,num_count=n); plan=p['plan']
                observed[mode]=(p,execute_learned(executor,nums,plan))
            g=row['plan'];ans=row['answer'];trace=replay(g,nums)
            body,query=txt.rsplit('. ',1);body+='.'
            if ('body_sha256' in row and sha256(body.encode()).hexdigest()!=row['body_sha256']) or not query or re.search(r'[0-9]',query):
                raise ValueError('incorrect matched reader scope')
            if len(g)!=5 or not all(0<=v<=127 for v in trace) or trace[-1]!=ans:raise ValueError('bad independent answer')
            which=row.get('variant',row.get('mode'))
            if which not in ('literal','coreference'):raise ValueError('wrong matched contrast label')
            for mode,(p,z) in observed.items():
                plan=p['plan']; metrics=dict(rows=1,has_plan=plan is not None,depth2=p['predicted_depth']==2,
                      exact_structural=semantically_equal(plan,g),neural_correct=z['status']=='ok' and z['answer']==ans,
                      actual_steps=p['actual_steps'],question_body_lexical_overlap=len(words(query)&words(body)))
                counts[f'{mode}:{which}'].update(metrics)
                by[(mode,row['parent'])].append((which,body,query,g,ans,nums,plan,metrics))
    for (mode,parent),items in by.items():
        if len(items)!=2:raise ValueError('unmatched pair')
        d={t[0]:t for t in items}
        x=d['literal'];y=d['coreference']
        if x[1]!=y[1] or x[2]==y[2] or x[3:6]!=y[3:6]:raise ValueError('pair changes story or mathematical referent')
        m=dict(pairs=1,both_have_plan=x[6] is not None and y[6] is not None,
            changed_prediction=x[6]!=y[6], both_answers=x[7]['neural_correct'] and y[7]['neural_correct'],
            both_correct_plans=x[7]['exact_structural'] and y[7]['exact_structural'],
            literal_only_correct=x[7]['neural_correct'] and not y[7]['neural_correct'],
            coreference_only_correct=y[7]['neural_correct'] and not x[7]['neural_correct'])
        counts[mode+':paired'].update(m)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,scope='original unchanged-goal lexical coreference pairs',
      fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      methodology='raw predictions completed before reading reference; no exact fallback; forced depth is a separate offline diagnostic'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--version',type=int,choices=(52,54),default=52)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
