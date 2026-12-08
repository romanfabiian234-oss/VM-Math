"""Verify replay leaves identical inference tensors and real checkpoint progress."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from experiment_queue import atomic


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(root,out,threads):
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    c=process_time(); results={}
    for arm in ('active','detached'):
        for seed in (37,83):
            k=f'{arm}-{seed}'
            old=root/f'temporal-event-op-v37-fit-{k}'
            new=root/f'temporal-event-replay-v37-fit-{k}'
            x=json.loads((old/'result.json').read_text());y=json.loads((new/'result.json').read_text())
            labels=('data_sha256','initial_sha256','order_sha256','targets_sha256')
            if x['history'] or any(x['config'][p]!=y['config'][p] for p in labels):
                raise ValueError('unexpected historic evidence or changed training inputs')
            if [v['step'] for v in y['history']]!=[100,200,300,400,500,600,650] or y['starting_step']!=0:
                raise ValueError('training history does not cover required real saves')
            p=old/'weights.npz';q=new/'weights.npz'
            with np.load(p,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
                keys=set(a.files)-{'metadata'}
                if keys!=set(b.files)-{'metadata'} or any(
                    a[t].dtype!=b[t].dtype or a[t].shape!=b[t].shape or a[t].tobytes()!=b[t].tobytes() for t in keys
                ):raise ValueError('inference tensors changed; original audit cannot be reused')
            native=new/'resume.pt'
            z=torch.load(native,map_location='cpu',weights_only=True)
            if z['step']!=650 or z['history']!=y['history'] or z['contract']!=y['config'] or not z['rng'].numel():
                raise ValueError('saved position, random generator state or history differs')
            if not z['optimizer']['state'] or any(float(s['step'])!=650 for s in z['optimizer']['state'].values()):
                raise ValueError('AdamW progress does not agree')
            for weight,report in ((p,x),(q,y)):
                if digest(weight)!=report['weights_sha256']:raise ValueError('weights receipt differs')
            results[k]=dict(tensors=len(keys),exact_inference_tensors=True,old_weights_sha256=digest(p),
                            replay_weights_sha256=digest(q),native_sha256=digest(native),checkpoint_steps=[j['step'] for j in y['history']])
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    atomic(out,dict(results=results,gate=True,cpu_seconds=process_time()-c))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args();run(a.root,a.out,a.threads)
