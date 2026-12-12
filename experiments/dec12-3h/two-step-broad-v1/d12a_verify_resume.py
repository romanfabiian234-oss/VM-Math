"""Compare a trusted private joined-trainer snapshot against an independent
uninterrupted replay from the official TRAIN bytes. No test questions needed."""
import argparse,json
from pathlib import Path
import torch
import d12a_continuation as cont

def same(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor)and a.dtype==b.dtype and a.shape==b.shape and a.detach().numpy().tobytes()==b.detach().numpy().tobytes()
    if isinstance(a,dict):return isinstance(b,dict)and set(a)==set(b)and all(same(v,b[k])for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a)==type(b)and len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
    return type(a)==type(b)and a==b

def verify(train,seed,file,expected):
    state=cont.build(train)
    resume=cont.restore(train,state,seed,file,expected)
    actual=cont.snapshot(resume)
    direct=cont.advance(cont.fresh(train,state,seed),state,resume['step'])
    expected_state=cont.snapshot(direct)
    diff=[k for k in actual if not same(expected_state[k],actual[k])]
    if diff:raise ArithmeticError('uninterrupted comparison failed: '+','.join(diff))
    return dict(seed=seed,step=resume['step'],state_equal=True,model_tensors=len(actual['model']),
        optimizer_slots=len(actual['optimizer']['state']),equal_fields=sorted(actual),chain=actual['chain'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True,choices=cont.learner.core.SEEDS)
    p.add_argument('--checkpoint',required=True,nargs=2,metavar=('NPZ','TRUSTED_SHA256'))
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print(json.dumps(verify(a.train,a.seed,*a.checkpoint),sort_keys=True))
