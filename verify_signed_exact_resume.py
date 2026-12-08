"""Resume one saved mid-training checkpoint and verify exact signed-router tensors."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


def exact(x,y,torch):
    if type(x) is not type(y):return False
    if isinstance(x,torch.Tensor):
        return x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y)
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(exact(x[k],y[k],torch) for k in x)
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(exact(i,j,torch) for i,j in zip(x,y,strict=True))
    return x==y


def run(a):
    import torch
    from train_neural_transfer_story_antisymmetric_v15 import fit,SCHEMA
    c,w=process_time(),perf_counter()
    mid=torch.load(a.mid,map_location='cpu',weights_only=True)
    cfg=mid['contract'];start=mid['step']
    if cfg['schema']!=SCHEMA or cfg['seed']!=a.seed or cfg['arm']!='tied' or not 0<start<cfg['steps']:
        raise ValueError('not an intermediate tied checkpoint')
    trials=a.out.parent/'resumed'
    trials.mkdir(exist_ok=True,parents=True)
    resume=trials/'resume.pt'
    if not resume.exists():os.link(a.mid,resume)
    ref=torch.load(a.original/'resume.pt',map_location='cpu',weights_only=True)
    if ref['step']!=cfg['steps'] or ref['contract']!=cfg:raise ValueError('incorrect uninterrupted control')
    r=fit(Namespace(arm=cfg['arm'],seed=cfg['seed'],parents=cfg['parents'],steps=cfg['steps'],
                    threads=a.threads,out=trials,resume=True))
    end=torch.load(resume,map_location='cpu',weights_only=True)
    fit_start=r['starting_step']
    metrics={k:exact(ref[k],end[k],torch) for k in ('model','optimizer','rng','contract')}
    metrics['weights_sha_identical']=sha256((trials/'weights.npz').read_bytes()).hexdigest()==sha256((a.original/'weights.npz').read_bytes()).hexdigest()
    gate=all(metrics.values()) and start==fit_start and end['step']==ref['step']==cfg['steps']
    obs=dict(gate=gate,results=metrics,seed=a.seed,input_step=start,resumed_from_step=fit_start,
             final_step=end['step'],mid_sha256=sha256(a.mid.read_bytes()).hexdigest(),
             original_sha256=sha256((a.original/'weights.npz').read_bytes()).hexdigest(),
             resumed_sha256=sha256((trials/'weights.npz').read_bytes()).hexdigest(),
             cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
             methodology='immutable mid-run clone, no primary checkpoint overwrite; compare every tensor and portable hash')
    atomic(a.out,obs)
    if not gate:raise ValueError('resume does not match uninterrupted control')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--mid',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
