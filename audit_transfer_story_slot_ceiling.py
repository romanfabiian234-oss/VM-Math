"""Offline repair-by-component with exact constrained decoder parity."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


def constrained(logits,n,torch,limit,*,start=None,events=None,ordered=False,signs=None):
    roles=logits['role_logits'][0,:n].to(torch.float64)
    ids=(torch.isfinite(roles).all(-1)&(roles[:,0]>-1e8)).nonzero().flatten().tolist()
    if len(ids)<3:return None
    q=roles[ids].log_softmax(-1)
    def event_scores(sl,k):
        z=q[:,sl]
        if signs is not None:
            g=signs[k]
            return z[:,g+1],dict.fromkeys(ids,g)
        scores,index=z.max(-1)
        return scores,dict(zip(ids,(index-1).tolist()))
    e1,s1=event_scores(slice(2,5),0);e2,s2=event_scores(slice(5,8),1)
    gains=[dict(zip(ids,(v-q[:,0]).tolist())) for v in (q[:,1],e1,e2)]
    candidates=[sorted(ids,key=lambda j:(-g[j],j))[:limit] for g in gains]
    if start is not None:
        if start not in ids:return None
        candidates[0]=[start]
    if events is not None:
        if not all(e in ids for e in events):return None
        candidates[1:]=[[events[0]],[events[1]]] if ordered else [list(events),list(events)]
    key=min(((-sum(g[j] for g,j in zip(gains,idx)),idx) for idx in product(*candidates)
             if len(set(idx))==3),default=None)
    if key is None:return None
    a,b,c=key[1]
    return [a,s1[b],b,s2[c],c]


def main(a):
    import torch
    from neural_transfer_story_frames import collate,choose
    from neural_transfer_story import execute_plan
    from neural_transfer_story_local_roles import PER_HEAD_LIMIT
    if a.version==16:
        from train_neural_transfer_story_raw_pairs_v16 import load_model
    elif a.version==15:
        from train_neural_transfer_story_antisymmetric_v15 import load_model
    elif a.version==14:
        from train_neural_transfer_story_factorized_v14 import load_model
    else:
        from train_neural_transfer_frames_replay_v11 import load_model
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_exec
    from audit_neural_transfer_story import physical
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('unexpected fixture')
    rows=json.loads(raw)['rows']
    net,ncfg=load_model(a.weights);ex,ecfg=load_exec(a.executor)
    if ncfg['seed']!=a.seed or ecfg['seed']!=a.seed or len(rows)!=40:raise ValueError('unmatched diagnostic inputs')
    result={k:Counter() for k in ['baseline','opening','unordered_events','ordered_events','known_signs',
                   'ordered_events_signs','all_pointers','full_plan']}
    with torch.inference_mode():
        for row in rows:
            text,nums=physical(row)
            out=net(**collate([text]))
            gold=row['plan']
            if gold is None:continue
            a0,b1,e1,b2,e2=gold
            base=constrained(out,len(nums),torch,PER_HEAD_LIMIT)
            rawplan=choose(out,num_count=len(nums),require_answerable=False)['plan']
            if base!=rawplan:raise ValueError('counterfactual decoder mismatch')
            variants=dict(baseline={},opening={'start':a0},
                          unordered_events={'events':(e1,e2)},
                          ordered_events={'events':(e1,e2),'ordered':True},
                          known_signs={'signs':(b1,b2)},
                          ordered_events_signs={'events':(e1,e2),'ordered':True,'signs':(b1,b2)},
                          all_pointers={'start':a0,'events':(e1,e2),'ordered':True},
                          full_plan={'start':a0,'events':(e1,e2),'ordered':True,'signs':(b1,b2)})
            for k,kw in variants.items():
                plan=constrained(out,len(nums),torch,PER_HEAD_LIMIT,**kw) if kw else base
                calc=execute_plan(ex,text,plan) if plan else None
                result[k].update(rows=1,plan_exact=plan==gold,numeric_correct=bool(calc and calc['answer']==row['answer']),
                        opening_exact=bool(plan and plan[0]==a0),
                        unordered_events_exact=bool(plan and set(plan[2:5:2])=={e1,e2}),
                        ordered_events_exact=bool(plan and plan[2:5:2]==[e1,e2]),
                        signs_exact=bool(plan and plan[1:4:2]==[b1,b2]))
    if result['full_plan']['plan_exact']!=32 or result['full_plan']['numeric_correct']!=32:raise ValueError('broken oracle')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,seed=a.seed,fixture_sha256=a.fixture_sha,
                    weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                    methodology='offline constraint allocation after raw-only forward; valid supported cases, score parity, no live oracle'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--version',type=int,choices=(11,14,15,16),default=11)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--executor',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    main(p.parse_args())
