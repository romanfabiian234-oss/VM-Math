"""Offline diagnostic: does the learned candidate list contain the exact plan?"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


KS=(1,3,5,10,25)


def rank_roles(role_logits):
    """Exact score ranking on observed physical positions. No answer is consulted."""
    n=role_logits.shape[0]
    if not 3<=n<=10:raise ValueError('candidate work outside bounded study')
    q=role_logits.detach().double().log_softmax(-1)
    if not q.isfinite().all():raise ValueError('nonfinite role logits')
    g=(q-q[:,:1]).tolist()
    rows=[]
    for a,b,c in permutations(range(n),3):
        for s,t in product(range(3),repeat=2):
            score=g[a][1]+g[b][s+2]+g[c][t+5]
            rows.append((-score,(a,b,c),(s,t),(a,s-1,b,t-1,c)))
    rows.sort()
    return [x[-1] for x in rows]


def run(a):
    import torch
    from audit_neural_transfer_story import physical
    from neural_transfer_story_antisymmetric import choose,collate
    from train_neural_transfer_story_raw_pairs_v16 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('wrong sealed fixture')
    rows=json.loads(raw)['rows']
    if len(rows)!=40:raise ValueError('wrong fixture size')
    net,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('wrong model seed')
    bins=defaultdict(Counter);by_pair=defaultdict(list);details=[]
    with torch.inference_mode():
        for row in rows:
            text,nums=physical(row)
            out=net(**collate([text]))
            gold=row['plan']
            if gold is None:
                bins['total']['unknown_rows']+=1
                bins['total']['unknown_gate_accepts']+=int(out['answerable'][0].argmax())
                continue
            choices=rank_roles(out['role_logits'][0,:len(nums)])
            top=choose(out,num_count=len(nums),require_answerable=False)['plan']
            if top!=list(choices[0]):raise ValueError('beam baseline parity failed')
            r=1+choices.index(tuple(gold))
            accept=bool(int(out['answerable'][0].argmax()))
            for f in ('total',row['family']):
                q=bins[f]
                q['rows']+=1
                q['max_candidates']=max(q['max_candidates'],len(choices))
                q['rank_sum']+=r
                for k in KS:
                    q[f'top{k}']+=r<=k
                    q[f'top{k}_with_gate']+=r<=k and accept
            by_pair[row['parent']].append((r,accept))
            details.append(dict(id=row['id'],rank=r,accepted_by_support=accept,n_candidates=len(choices)))
    if bins['total']['rows']!=32 or len(by_pair)!=16 or any(len(v)!=2 for v in by_pair.values()):
        raise ValueError('expected 16 complete sealed pairs')
    for k in KS:
        bins['total'][f'pairs_top{k}']=sum(all(r<=k for r,_ in v) for v in by_pair.values())
        bins['total'][f'pairs_top{k}_with_gate']=sum(all(r<=k and b for r,b in v) for v in by_pair.values())
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=bins,details=details,seed=a.seed,arm=cfg['arm'],fixture_sha256=a.fixture_sha,
           weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,
           wall_seconds=perf_counter()-w,methodology='offline exact identity of candidate only; no answer-based reranking, scoring oracle or deployment'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
