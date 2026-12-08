"""Measure actual learned stopping, static prediction parity and independent plan quality."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter,process_time

from audit_three_step_story_v26 import canonical,replay as replay_three
from audit_gsm8k_two_step_planner import structural,replay as replay_two
from experiment_queue import atomic


def replay(p,d):
    return list(replay_two(p,d)) if len(p)==5 else replay_three(p,d)


def semantically_equal(p,q):
    if p is None or len(p)!=len(q):return False
    f=structural if len(p)==5 else canonical
    return f(p)==f(q)


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic,choose_at_depth
    from train_neural_mixed_depth_v30 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    x=json.loads(data);rows=x['rows'] if isinstance(x,dict) else x
    if len(rows)!=40 or len({r['text'] for r in rows})!=40:raise ValueError('unexpected independent inventory')
    net,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('seed mismatch')
    cnt=[0];dynamic_ms=[];static_ms=[]
    def hook(*_):
        cnt[0]+=1
    handle=net.cell.register_forward_hook(hook)
    counts=defaultdict(Counter);groups=defaultdict(list);details=[]
    try:
        with torch.inference_mode():
            warm=collate([rows[0]['text']]);net(**warm,dynamic=True);net(**warm)
            for ix,r in enumerate(rows):
                raw=r['text'];digits=list(map(int,re.findall(r'[0-9]+',raw)))
                batch=collate([raw])
                if int(batch['num_mask'].sum())!=len(digits):raise ValueError('visible numeral inventory differs')
                out={};steps={};elapsed={}
                for dyn in ([True,False] if ix%2 else [False,True]):
                    cnt[0]=0;t=perf_counter()
                    out[dyn]=net(**batch,dynamic=dyn)
                    elapsed[dyn]=perf_counter()-t;steps[dyn]=cnt[0]
                dynamic_ms.append(1000*elapsed[True]);static_ms.append(1000*elapsed[False])
                d=choose_dynamic(out[True],num_count=len(digits));prediction=d['predicted_depth']
                if steps[True]!=d['actual_steps'] or steps[False]!=3:
                    raise ValueError('actual counted recurrent calls disagreed with receipt')
                s=choose_at_depth(out[False],prediction,num_count=len(digits))
                if s['plan']!=d['plan'] or any(not torch.equal(out[True][k],out[False][k])
                    for k,v in out[True].items() if isinstance(v,torch.Tensor)):
                    raise ValueError('dynamic and static executed prefix differs')
                gold=r['plan'];truth=(len(gold)-1)//2;traj=replay(gold,digits)
                if (truth not in (2,3) or (r.get('depth',truth)!=truth) or
                    any(not 0<=x<=127 for x in traj) or traj[-1]!=r['answer']):raise ValueError('fixture plan differs')
                known=choose_at_depth(out[False],truth,num_count=len(digits))['plan']
                p=d['plan']
                numeric=bool(p and replay(p,digits)[-1]==r['answer'])
                good=semantically_equal(p,gold)
                c1=dict(rows=1,depth_correct=prediction==truth,dynamic_steps=steps[True],static_steps=steps[False],
                        planned=p is not None,exact_plan=p==gold,equivalent_plan=good,answer_offline=numeric,
                        known_depth_equivalent=semantically_equal(known,gold),
                        known_depth_answer_offline=bool(known and replay(known,digits)[-1]==r['answer']))
                for key in ('total',f'depth{truth}'):
                    counts[key].update(c1)
                groups[r['parent']].append((truth,prediction==truth,good,digits))
                details.append(dict(id=r['id'],predicted_depth=prediction,actual_steps=steps[True],
                                    predicted_plan=p,correct_depth=prediction==truth,**c1))
    finally:handle.remove()
    if len(groups)!=20 or any(len(v)!=2 or {r[0] for r in v}!={2,3} or v[0][3]!=v[1][3] for v in groups.values()):
        raise ValueError('unexpected paired scope')
    counts['total']['pairs_both_depths']=sum(all(r[1] for r in v) for v in groups.values())
    counts['total']['pairs_both_plans']=sum(all(r[2] for r in v) for v in groups.values())
    actual=dict(dynamic_median_ms=median(dynamic_ms),static_median_ms=median(static_ms),
                dynamic_total_forward_ms=sum(dynamic_ms),static_total_forward_ms=sum(static_ms))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,details=details,seed=a.seed,arm=cfg['arm'],fixture_sha256=a.fixture_sha,
                      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),timing=actual,
                      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                      methodology='counted recurrent hooks, fixed raw-only argmax, static prediction parity; known-depth and arithmetic offline only'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
