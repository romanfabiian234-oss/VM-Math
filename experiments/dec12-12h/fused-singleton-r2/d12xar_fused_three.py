"""Experimental three-state, three-slot singleton chart fusion.

Trusted CPU tensor snapshots, detached evaluation, fixed support. This
module consumes no prompts, labels or teacher outputs. Its output differs
from the reference head by a query-specific additive constant and floating
roundoff. Standardize per query BEFORE combining with any other scorer.
"""
from itertools import permutations,product
import numpy as np
import torch
from torch.nn.functional import gelu

MARGIN=1e-4  # empirical trigger only, not an arithmetic roundoff bound
LEFT=np.array([0,0,1,1,2,2])
RIGHT=np.array([1,2,2,0,0,1])
REV=np.array([0,4,2,5,1,3,6,7])

def check(test,label):
    if not test:raise ValueError(label)

class FusedThree:
    def __init__(self,nets,maps):
        check(len(nets)==3 and all(m.arm=='detach' and not m.training and
            not m.dropout.training and m.norm.normalized_shape==(48,)and
            m.norm.eps==1e-5 and np.array_equal(m.reverse.numpy(),REV)for m in nets),'architecture')
        self.eps=nets[0].norm.eps
        def read(name):
            a=np.stack([m.state_dict()[name].detach().numpy()for m in nets])
            check(a.dtype==np.float32 and np.isfinite(a).all(),'finite weights')
            return a.astype(np.float64)
        w=lambda name:read(name+'.weight')
        b=lambda name:read(name+'.bias')
        self.D=w('doc');self.db=b('doc')
        self.N=w('nodes').transpose(0,2,1);self.nb=b('nodes')[:,None,:]
        self.F=w('first').transpose(0,2,1);self.S=w('second').transpose(0,2,1)
        self.L=w('links').transpose(0,2,1);self.lb=b('links')[:,None,:]
        self.scale=w('norm')[:,None,:];self.shift=b('norm')[:,None,:]
        self.O=w('out').transpose(0,2,1);self.ob=b('out')[:,None,:]
        self.G=w('goal');self.gb=b('goal')
        self.dim=w('dimension').mean(0)[0]
        pair,op,flag,route=(a.detach().numpy().copy()for a in maps)
        check(all(a.dtype==np.int64 and a.shape==(144,3)for a in(pair,op,flag)),'path support')
        check((np.sort(pair,axis=1)==np.arange(3)).all(),'all-pairs requirement')
        check(0<=op.min() and op.max()<6 and 0<=flag.min()and flag.max()<2,'operation/flag')
        check(route.shape==(144,)and route.dtype==np.int64 and np.array_equal(route,np.tile(np.arange(24),6)),'route')
        self.pair=pair;self.op=op;self.flag=flag+6;self.route=route
        self.shapes=((1,self.D.shape[-1]),(1,3,self.N.shape[1]),(1,6,self.L.shape[1]),(1,144,len(self.dim)))
    def bytes(self):return sum(a.nbytes for a in vars(self).values()if type(a)is np.ndarray)
    def centered_input(self,d,x,r,typed):
        """One ordered singleton. r order is 01,02,12,10,20,21.

        Inputs are canonical float32 CPU tensors. The returned vector
        still needs the original per-query mean/std transform. Never
        substitute it for absolute logits, likelihoods or raw gradients.
        """
        check((d.shape,x.shape,r.shape,typed.shape)==self.shapes and
              all(a.dtype==torch.float32 for a in(d,x,r,typed)),'singleton geometry')
        doc=self.D@d.numpy()[0]+self.db
        node=x.numpy()@self.N+self.nb
        raw=r.numpy()@self.L+self.lb
        raw+=doc[:,None,:]
        raw+=(node@self.F)[:,LEFT]
        raw+=(node@self.S)[:,RIGHT]
        raw-=raw.mean(2,keepdims=True)
        raw/=np.sqrt((raw*raw).mean(2,keepdims=True)+self.eps)
        h=gelu(torch.from_numpy(raw*self.scale+self.shift)).numpy()
        both=h@self.O+self.ob
        logits=(both[:,:3]+both[:,3:][:,:,REV]).mean(0)*.5
        goal=((self.G@doc[:,:,None]).squeeze(-1)+self.gb).mean(0)
        paths=(logits[self.pair,self.op]+logits[self.pair,self.flag]).sum(1)
        return paths+goal[self.route]+typed.numpy()[0]@self.dim

def guarded_first(score,legal,reference):
    """Fixed 144-score first-legal-max, with empirical tie fallback.

    Call only with an independent, trusted reference returning the original
    logits for this same input and layout. No arbitrary callback is loaded.
    """
    check(legal.dtype==np.bool_ and legal.shape==(144,)and legal.any(),'legal mask')
    def validate(z):
        check(z.dtype==np.float64 and z.shape==(144,)and np.isfinite(z).all(),'scores')
    validate(score)
    active=np.where(legal,score,-np.inf)
    i=int(active.argmax());first=active[i];active[i]=-np.inf
    if first-active.max()>MARGIN:return i,False
    z=reference();validate(z)
    return int(np.where(legal,z,-np.inf).argmax()),True
