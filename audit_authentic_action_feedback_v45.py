"""Evaluate learned action feedback on original continuation minimal pairs."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_feasible_depth_v39 import legal_cap
from audit_mixed_depth_v30 import replay,semantically_equal
from experiment_queue import atomic


def first_key(p):
    if p is None or len(p)<3:return None
    i,op,j=p[:3]
    return (op,tuple(sorted((i,j))) if op in ('+','*') else (i,j))


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic
    if a.model_version==49:
        from neural_cross_sentence_attention_v49 import collate
        from train_neural_cross_sentence_attention_v49 import load_model
    elif a.model_version==46:
        from train_neural_authentic_continuation_aux_v46 import load_model
    else:
        from train_neural_authentic_action_feedback_v45 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    blob=a.fixture.read_bytes()
    if sha256(blob).hexdigest()!=a.fixture_sha:raise ValueError('fixture changed')
    rows=json.loads(blob)['rows']
    if len(rows) not in (36,40) or len({r['id'] for r in rows})!=len(rows):raise ValueError('bad fixture inventory')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('bad checkpoint seed')
    exec0=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter);pairs=defaultdict(lambda:defaultdict(list));details=[]
    with torch.inference_mode():
        for r in rows:
            digits=list(map(int,re.findall(r'[0-9]+',r['text'])))
            b=collate([r['text']]);n=int(b['num_mask'].sum())
            if n!=len(digits) or not 3<=n<=5:raise ValueError('bad physical inventory')
            runs={}
            for setting in ('raw','fixed2_diagnostic'):
                h=model.depth.register_forward_hook(lambda _, args, out:legal_cap(out,n if setting=='raw' else 3))
                try:z=model(**b,dynamic=True)
                finally:h.remove()
                decision=choose_dynamic(z,num_count=n); p=decision['plan']
                runs[setting]=(p,decision['actual_steps'],execute_learned(exec0,digits,p))
            gold=r['plan'];answer=r['answer'];g=replay(gold,digits)
            if len(gold)!=5 or g[-1]!=answer or any(not 0<=v<=127 for v in g):
                raise ValueError('bad reference replay')
            d={'id':r['id']}
            for setting,(p,steps,response) in runs.items():
                k=first_key(p);gt=first_key(gold); valid=p is not None and len(p)==5
                first=k==gt; continuation=valid and p[3:]==gold[3:]
                m=dict(rows=1, two_step_plan=valid, actual_steps=steps,first_correct=first,
                       continuation_correct=continuation,second_operator=bool(valid and p[3]==gold[3]),
                       second_source=bool(valid and p[4]==gold[4]),first_and_continuation=first and continuation,
                       equivalent_plan=semantically_equal(p,gold),
                       neural_correct=response['status']=='ok' and response['answer']==answer)
                group=r.get('continuation_change',r.get('cross_context',r.get('family','other')))
                for sub in ('total',str(group)):
                    if sub=='total' and sub==r.get('continuation_change'):raise ValueError('scope collides')
                    counts[f'{setting}:{sub}'].update(m)
                if a.matched:
                    pairs[setting][r['parent']].append((m,k,p[3:] if valid else None,gt,gold[3:],digits,answer,g[0]))
                d[setting]=m
            details.append(d)
    if a.matched:
        for setting,ps in pairs.items():
            if len(ps)*2!=len(rows) or any(len(v)!=2 for v in ps.values()):raise ValueError('not a balanced contrast panel')
            for vals in ps.values():
                u,v=vals
                if u[3]!=v[3] or u[5]!=v[5] or u[6]==v[6] or u[7]!=v[7] or sum(a!=b for a,b in zip(u[4],v[4],strict=True))!=1:
                    raise ValueError('not a true single continuation intervention')
            s=counts[f'{setting}:total']
            s.update(pairs=len(ps),pairs_first_stable=sum(a[1] is not None and a[1]==b[1] for a,b in ps.values()),
              pairs_both_first_correct=sum(a[0]['first_correct'] and b[0]['first_correct'] for a,b in ps.values()),
              pairs_both_continuations_correct=sum(a[0]['continuation_correct'] and b[0]['continuation_correct'] for a,b in ps.values()),
              pairs_both_answered_correct=sum(a[0]['neural_correct'] and b[0]['neural_correct'] for a,b in ps.values()))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,details=details,scope='matched new continuation' if a.matched else 'prior original two-step',
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),fixture_sha256=a.fixture_sha,
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       methodology='only raw text influences normal plan; fixed two-step diagnostic is separate; neural arithmetic only, all gold is evaluated after both runs'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--matched',action='store_true')
    p.add_argument('--model-version',type=int,choices=(45,46,49),default=45)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
