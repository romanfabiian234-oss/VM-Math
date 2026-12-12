"""Experimental CPU update fusion for compact VM-Math language planners.
The two losses and examples per optimizer update do not change. Merging
the primary and auxiliary calls changes FP rounding and the training path;
this is NOT a claim of bitwise-equivalent checkpoints.
"""
import random
import torch
from torch.nn import functional as F
import d12a_broad_package as core

def encode_batches(T,A,arm):
    if arm not in core.ARMS:raise ValueError('unknown arm')
    v=core.vocab(T+A)
    aux=core.aux_lattice(A)
    truth=core.extended_targets(T)[0] if arm=='mean_domain' else core.lattice_targets(T,True)
    x=core.tensorize(T+A,v)
    return v,x,truth,aux,len(T),len(A)

def draw(state,rng):
    _,x,truth,aux,n,m=state
    return rng.choices(range(n),k=16),rng.choices(range(m),k=16)

def objective(net,state,batch,joined=True):
    v,x,truth,aux,n,m=state
    idx,sub=batch
    second=[i+n for i in sub]
    if joined:
        h=net(*core.select(x,idx+second))
        main=tuple(s[:len(idx)] for s in h)
        partial=h[0][len(idx):]
    else:
        main=net(*core.select(x,idx))
        partial=net(*core.select(x,second))[0]
    z,g,h,k=core.score(main,truth,idx)
    a=(z.logsumexp(-1)-z.masked_fill(~g,-torch.inf).logsumexp(-1)).mean()
    b=F.cross_entropy(h,k,ignore_index=-100,reduction='sum')/k.ne(-100).sum().clamp_min(1)
    c=core.first_loss(partial,aux,sub)
    return a+.5*b+.35*c,(a,b,c)

def setup(state,seed):
    torch.manual_seed(seed)
    net=core.Virtual(state[0],'mean')
    opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.01)
    return net,opt,random.Random(seed)

def update(net,opt,state,batch,joined=True):
    opt.zero_grad(set_to_none=True);net.train()
    loss,parts=objective(net,state,batch,joined)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return [float(w.detach()) for w in parts]

def train(train_path,seed,arm,*,joined=True):
    T,A=core.prepare(train_path)
    state=encode_batches(T,A,arm)
    net,opt,rng=setup(state,seed)
    for _ in range(540):update(net,opt,state,draw(state,rng),joined)
    return net.eval(),state[0]
