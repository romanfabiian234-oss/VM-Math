"""CPU training speed study. Requires only the public VM-Math planner modules.
Saves new FP32 archives and never overwrites a previous run.
"""
from pathlib import Path
import argparse,json,time,hashlib
import torch
import d12a_joined_update as implementation
import d12a_projection_runtime as projection

def rebuild(train,seed,joined):
    if seed not in implementation.core.SEEDS:raise ValueError('unregistered seed')
    t=time.perf_counter();model,v=implementation.train(train,seed,'mean_domain',joined=joined)
    elapsed=time.perf_counter()-t
    payload=implementation.core.export(model,v,'fp32')
    sig=hashlib.sha256(payload).hexdigest()
    restored=implementation.core.Virtual.from_archive(payload,sig)
    return restored,payload,dict(seed=seed,joined=joined,sha256=sig,bytes=len(payload),seconds_including_preprocessing=elapsed)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--test',type=Path)
    p.add_argument('--seed',type=int,required=True,choices=implementation.core.SEEDS)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--unmerged',action='store_true')
    a=p.parse_args()
    if a.archive.exists():raise FileExistsError('supply a fresh archive path')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model,blob,meta=rebuild(a.train,a.seed,not a.unmerged)
    with a.archive.open('xb') as f:f.write(blob)
    if a.test:meta['signed']=projection.benchmark([model],a.test)
    print(json.dumps(meta,sort_keys=True))
