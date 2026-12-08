"""Offline readout of both predictions per raw endpoint-exchange pair."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


def run(a):
    import torch
    from audit_neural_transfer_story import physical
    from neural_transfer_story_antisymmetric import collate
    if a.version==16:
        from train_neural_transfer_story_raw_pairs_v16 import load_model
    else:
        from train_neural_transfer_story_antisymmetric_v15 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    rows=json.loads(data)['rows']
    if len(rows)!=40:raise ValueError('unexpected fixture length')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('seed mismatch')
    predictions=[]
    with torch.inference_mode():
        for row in rows:
            text,nums=physical(row)
            out=model(**collate([text]))
            signs=out['sign_logits'][0,:len(nums)]
            if not torch.isfinite(signs).all():raise ValueError('nonfinite signed evidence')
            predictions.append((nums,(signs.argmax(-1)-1).tolist(),(signs[:,2]-signs[:,0]).tolist()))
    # Targets are never supplied to the model. Compare after all 40 forwards.
    groups=defaultdict(list)
    for row,(nums,p,margin) in zip(rows,predictions,strict=True):
        gold=row['plan']
        if gold is None:continue
        signs={gold[2]:gold[1],gold[4]:gold[3]}
        groups[row['parent']].append((nums,p,margin,signs,row['family']))
    by=defaultdict(Counter);details=[]
    for parent,rr in groups.items():
        if len(rr)!=2 or rr[0][0]!=rr[1][0] or rr[0][-1]!=rr[1][-1]:
            raise ValueError('comparison is not a same-numeral sibling pair')
        x,y=rr
        for i in sorted(x[3].keys()&y[3].keys()):
            g0,g1=x[3][i],y[3][i]
            r0,r1=x[1][i],y[1][i]
            target='flipped' if g0==-g1 and g0!=0 else 'stable_zero' if g0==g1==0 else 'stable_nonzero' if g0==g1 else 'other'
            by[target].update(positions=1,left_correct=r0==g0,right_correct=r1==g1,
                              both_correct=r0==g0 and r1==g1,prediction_flipped=r0==-r1 and r0!=0,
                              both_zero=r0==r1==0,
                              move_correct=bool(g0!=g1 and (y[2][i]-x[2][i])*(g1-g0)>0))
            details.append(dict(parent=parent,physical=i,gold=[g0,g1],predicted=[r0,r1],kind=target))
    if len(groups)!=16 or by['flipped']['positions']<8:
        raise ValueError('missing independent directional coverage')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=by,details=details,seed=a.seed,arm=cfg['arm'],fixture_sha256=a.fixture_sha,
                    weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                    cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                    methodology='raw-only full passes; group and score shared physical positions offline'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--version',type=int,choices=(15,16),default=15)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
