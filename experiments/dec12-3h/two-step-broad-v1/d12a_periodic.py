"""Periodic checkpoints *inside* one joined-training invocation.

Never launches another worker. Each callback receives a verified checkpoint
receipt after publication. Keep it and its path in the caller's existing
trusted experiment record; never trust the highest numbered file on disk.
Use a fresh directory on every invocation, including on resume.
"""
import argparse,json,time
from pathlib import Path
import torch
import d12a_continuation as cont

def train(train_path,seed,output,*,every=135,target=cont.HORIZON,resume=None,notify=None):
    if type(every)is not int or not 1<=every<=cont.HORIZON:raise ValueError('invalid save interval')
    if type(target)is not int or not 1<=target<=cont.HORIZON:raise ValueError('invalid target')
    dest=Path(output)
    if dest.exists():raise FileExistsError('supply a fresh generation directory')
    state=cont.build(Path(train_path))
    run=cont.fresh(Path(train_path),state,seed) if resume is None else cont.restore(Path(train_path),state,seed,*resume)
    if target<=run['step']:raise ValueError('target must exceed the restored step')
    dest.mkdir(mode=0o700,parents=False,exist_ok=False)
    while run['step']<target:
        start=run['step'];t0=time.monotonic()
        cont.advance(run,state,min(target,start+every))
        t1=time.monotonic()
        filename='step-%04d.npz'%run['step']
        receipt=cont.save(run,dest/filename)
        receipt.update(filename=filename,seed=seed,previous_step=start,train_s=t1-t0,save_s=time.monotonic()-t1)
        if notify is not None:notify(receipt.copy())
    return run,receipt
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True,type=Path);p.add_argument('--seed',required=True,type=int,choices=cont.learner.core.SEEDS)
    p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--every',type=int,default=135)
    p.add_argument('--target',type=int,default=cont.HORIZON)
    p.add_argument('--resume',nargs=2,metavar=('NPZ','TRUSTED_SHA256'))
    a=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    train(a.train,a.seed,a.out_dir,every=a.every,target=a.target,resume=a.resume,
          notify=lambda o:print(json.dumps(o,sort_keys=True),flush=True))
