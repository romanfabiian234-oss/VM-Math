"""Offline intervention on predicted participant probabilities; never a live answerer."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from experiment_queue import atomic


def targets(key,n):
    q=key['query_tokens']
    x,y={},{}
    for item in key['frames']:
        i=item['physical_number']
        a,b=item['source_tokens'],item['target_tokens']
        if not 0<=i<n or set(a)&set(b):raise ValueError('invalid offline role key')
        x[i],y[i]=a,b
    return [{0:q}, x,y]


def controlled(model,batch,t,torch,module):
    real=module._prob
    calls=0
    def hook(scores,mask):
        nonlocal calls
        if calls>=3:raise ValueError('frame probabilities changed order')
        k=calls;calls+=1
        p=real(scores,mask)
        for i,idx in t[k].items():
            row=p[0] if k==0 else p[0,i]
            allowed=mask[0] if k==0 else mask[0,i]
            if not idx or len(set(idx))!=len(idx) or any(type(x)!=int or not 0<=x<len(row) or not allowed[x] for x in idx):
                raise ValueError('gold spans outside original probability mask')
            row.zero_()
            row[idx]=1/len(idx)
        return p
    with patch.object(module,'_prob',hook):
        out=model(**batch)
    if calls!=3:raise ValueError('unexpected number of participant probability blocks')
    return out


def run(a):
    import torch
    import neural_transfer_story_frames as m
    from train_neural_transfer_frames_semantic_v9 import load_model as load_v9
    from train_neural_transfer_frames_replay_v11 import load_model as load_v11
    from neural_transfer_story import execute_plan
    from audit_neural_transfer_story import physical
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_math
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('wrong causal audit fixture seal')
    rows=json.loads(raw)['rows']
    model,cfg=(load_v9 if a.version==9 else load_v11)(a.weights)
    executor,ecfg=load_math(a.executor)
    if cfg['seed']!=a.seed or ecfg['seed']!=a.seed:raise ValueError('seed mismatch')
    metrics={k:Counter() for k in ('baseline','oracle_query','oracle_ends','oracle_both','known_plan')};details=[]
    with torch.inference_mode():
        for row in rows:
            if row.get('span_key') is None or row.get('plan') is None:continue
            text,nums=physical(row)
            batch=m.collate([text]); first=model(**batch)
            noop=controlled(model,batch,[{},{},{}],torch,m)
            if any(not torch.equal(first[k],noop[k]) for k in first):raise ValueError('intervention hook breaks baseline parity')
            t=targets(row['span_key'],len(nums))
            gold=row['plan']
            modes={'baseline':first,'oracle_query':controlled(model,batch,[t[0],{},{}],torch,m),
                   'oracle_ends':controlled(model,batch,[{},*t[1:]],torch,m),
                   'oracle_both':controlled(model,batch,t,torch,m),'known_plan':None}
            item={}
            for k,out in modes.items():
                if out is None: pred=gold
                else:
                    if not torch.equal(out['answerable'],first['answerable']):
                        raise ValueError('participant override contaminated eligibility head')
                    pred=m.choose(out,num_count=len(nums),require_answerable=False)['plan']
                ex=execute_plan(executor,text,pred) if pred else None
                exact=bool(pred is not None and list(pred)==list(gold))
                correct=bool(ex is not None and ex['answer']==row['answer'])
                metrics[k].update(rows=1,plan_exact=exact,answer_exact=correct,complete=exact and correct,invalid=not ex or ex['status']!='ok')
                item[k]={'plan':pred,'plan_exact':exact,'answer_exact':correct}
            details.append({'id':row['id'],'physical_events_with_oracle':len(t[1]),'conditions':item})
    if not details or metrics['known_plan']['complete']!=len(details):
        raise ValueError('missing offline span cases or broken executor control')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():raise FileExistsError(a.out)
    atomic(a.out,dict(results=metrics,details=details,seed=a.seed,fixture_sha256=a.fixture_sha,
                 weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,
                 wall_seconds=perf_counter()-w,methodology='offline participant intervention after verified raw-only forward; support gate ignored for supported span subset, not a deployable score'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',type=int,choices=(9,11),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--executor',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
