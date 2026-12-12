"""Opt-in exact-state resume of the joined CPU two-action trainer.

Use a fresh output path per generation. Keep the checkpoint private. Supply a
trusted SHA256 from a separate receipt when resuming; a hash is *not* a
signature. Loading arbitrary third-party state or concurrent writers to the
same artifact directory are outside this interface. Linux/POSIX local volume.
There is no scheduler here. A separate invocation must actually be launched.
"""
import argparse,hashlib,json,math,os,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import torch
import d12a_joined_update as learner
import neural_checkpoint as portable

SOURCES=('d12a_continuation.py','d12a_joined_update.py','d12a_broad_package.py',
 'd12a_runtime.py','d12a_portable_fit.py','d12s_integer_plan_classes.py',
 'd12s_integer_plan_extended.py','neural_checkpoint.py')
HORIZON=540
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def configuration(train,state,seed):
    if seed not in learner.core.SEEDS:raise ValueError('unknown seed')
    root=Path(__file__).resolve().parent
    return dict(format='vm-math/joined-cpu/1',seed=seed,threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),cpu=str(torch.backends.cpu.get_cpu_capability()),
        python=list(sys.version_info[:3]),numpy=str(np.__version__),torch=str(torch.__version__),
        matmul=str(torch.get_float32_matmul_precision()),mkldnn=bool(torch.backends.mkldnn.enabled),
        source_sha={p:sha(root/p)for p in SOURCES},data_sha=sha(train),
        input_sha=learner.core.INPUTS,vocabulary=learner.core.fingerprint(state[0]),
        recipe='mean_domain/joined/16+16/AdamW',planned_steps=HORIZON)

def build(train):
    T,A=learner.core.prepare(train)
    return learner.encode_batches(T,A,'mean_domain')

def digest_step(previous,i,batch,terms):
    msg=json.dumps((previous,i,batch,terms),allow_nan=False,separators=(',',':')).encode()
    return hashlib.sha256(msg).hexdigest()

def fresh(train,state,seed):
    model,opt,rng=learner.setup(state,seed)
    return dict(model=model,optimizer=opt,rng=rng,step=0,chain='0'*64,config=configuration(train,state,seed))

def advance(run,state,stop):
    if type(stop)is not int or not run['step']<stop<=HORIZON:raise ValueError('bad step range')
    for i in range(run['step']+1,stop+1):
        ids=learner.draw(state,run['rng'])
        terms=learner.update(run['model'],run['optimizer'],state,ids,True)
        run['chain']=digest_step(run['chain'],i,ids,terms)
        run['step']=i
    return run

def snapshot(run):
    return dict(config=run['config'],model=run['model'].state_dict(),optimizer=run['optimizer'].state_dict(),
        step=run['step'],chain=run['chain'],sampling=run['rng'].getstate(),torch_cpu=torch.get_rng_state())

def validate(obj,config):
    if set(obj)!={'config','model','optimizer','step','chain','sampling','torch_cpu'}:raise ValueError('state schema')
    if obj['config']!=config:raise ValueError('training recipe or environment mismatch')
    i=obj['step']
    if type(i)is not int or not 0<i<=HORIZON:raise ValueError('checkpoint step')
    if type(obj['chain'])is not str or len(obj['chain'])!=64 or any(c not in '0123456789abcdef'for c in obj['chain']):raise ValueError('trajectory digest')
    if not all(torch.isfinite(p).all()for p in obj['model'].values()):raise ValueError('nonfinite model')
    groups=obj['optimizer']['param_groups'];slots=obj['optimizer']['state']
    if len(groups)!=1 or len(slots)!=len(obj['model']) or set(slots)!=set(groups[0]['params']):raise ValueError('missing optimizer state')
    for key,p in zip(groups[0]['params'],obj['model'].values(),strict=True):
        state=slots[key]
        if set(state)!={'step','exp_avg','exp_avg_sq'}or state['step'].item()!=i:raise ValueError('optimizer step')
        for k in ('exp_avg','exp_avg_sq'):
            q=state[k]
            if q.dtype!=p.dtype or q.shape!=p.shape or not torch.isfinite(q).all():raise ValueError('invalid moments')
        if (state['exp_avg_sq']<0).any():raise ValueError('negative second moment')

def save(run,dest):
    # Build the full archive beside the destination, fsync, round-trip all
    # tensors and metadata, then expose it atomically without clobbering.
    target=Path(dest)
    obj=snapshot(run);validate(obj,run['config'])
    with tempfile.TemporaryDirectory(prefix='.vm-resume-',dir=target.parent) as tmp:
        stage=Path(tmp)/'pending.npz'
        portable.write(stage,obj)
        with stage.open('rb')as f:os.fsync(f.fileno())
        if not portable.same(obj,portable.read(stage)):raise ValueError('state changed during serialization')
        size=stage.stat().st_size;expected=sha(stage)
        os.link(stage,target)
        directory=os.open(target.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    return dict(step=run['step'],sha256=expected,bytes=size,chain=run['chain'])

def restore(train,state,seed,source,trusted):
    source=Path(source)
    if source.stat().st_size>32*1024**2:raise ValueError('checkpoint size')
    if sha(source)!=trusted:raise ValueError('checkpoint digest mismatch')
    with zipfile.ZipFile(source) as archive:
        parts=archive.infolist()
        if len(parts)>256 or sum(p.file_size for p in parts)>64*1024**2:raise ValueError('unexpected archive contents')
    obj=portable.read(source)
    config=configuration(train,state,seed);validate(obj,config)
    run=fresh(train,state,seed);m=run['model'];opt=run['optimizer']
    if opt.state_dict()['param_groups']!=obj['optimizer']['param_groups']:raise ValueError('optimizer recipe mismatch')
    m.load_state_dict(obj['model'],strict=True);opt.load_state_dict(obj['optimizer'])
    run['rng'].setstate(obj['sampling']);torch.set_rng_state(obj['torch_cpu'])
    run['step']=obj['step'];run['chain']=obj['chain']
    if not portable.same(snapshot(run),obj):raise ValueError('inexact restore')
    return run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=learner.core.SEEDS,required=True)
    p.add_argument('--stop',type=int,default=HORIZON)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',nargs=2,metavar=('NPZ','TRUSTED_SHA256'))
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.out.exists():raise FileExistsError('supply a fresh output path')
    state=build(a.train)
    r=fresh(a.train,state,a.seed) if not a.resume else restore(a.train,state,a.seed,*a.resume)
    print(json.dumps(save(advance(r,state,a.stop),a.out),sort_keys=True))
