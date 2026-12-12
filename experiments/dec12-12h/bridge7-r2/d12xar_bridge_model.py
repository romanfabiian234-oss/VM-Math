"""Fit only observed terminal labels against immutable source and destination.
No generator imports or bridge truth. These are shallow differentiable models.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import d12xar_bridge_core as C
ARMS=('permutation','independent','template')
INITS=(1201,2213,3319)
UPDATES=320
DT=torch.float64
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
def tup(v):return tuple(map(tup,v))if isinstance(v,list)else v
def event(dest,train,arm):
    """Every row is one observed (source-ID pair, opcode, output shift, terminal).
    Indicators denote unnormalized terminal likelihood. No matching on hidden IDs.
    """
    i,j,o,r,y=torch.tensor(train,dtype=torch.long).T
    t=torch.tensor(list(dest.values),dtype=torch.long).reshape(3,7,7)
    add=t[C.operations(dest)['plus']-7]
    if arm=='permutation':
        maps=torch.tensor(C.MAPS,dtype=torch.long)
        unshift=t[o[:,None]-7,maps[:,i].T,maps[:,j].T]
        design=torch.nn.functional.one_hot(maps,7).to(DT).reshape(-1,49)
        hit=(add[unshift,r[:,None]]==y[:,None]).to(DT)
        return lambda theta:hit@(design@theta.flatten()).softmax(0)
    if arm=='independent':
        assert (i!=j).all() # shared source ID handled in inference
        hit=(add[t[o-7],r[:,None,None]]==y[:,None,None]).to(DT)
        def likelihood(theta):
            p=theta.softmax(-1)
            return (hit*p[i,:,None]*p[j,None,:]).sum((1,2))
        return likelihood
    if arm=='template':
        hit=(add[:,r].T==y[:,None]).to(DT)
        return lambda theta:(theta[o-7,i,j].softmax(-1)*hit).sum(-1)
    raise ValueError('arm')
def fit(dest,train,arm,seed):
    """All presentations receive equal weight; one fixed full-batch schedule."""
    size=(3,7,7,7)if arm=='template'else (7,7)
    w=torch.zeros(size,dtype=DT)
    if arm!='template':
        w.normal_(std=.01,generator=torch.Generator().manual_seed(seed))
    prob=event(dest,train,arm)
    w.requires_grad_(True)
    opt=torch.optim.Adam([w],lr=.06,foreach=False)
    losses=[]
    for k in range(UPDATES):
        opt.zero_grad(set_to_none=True)
        loss=-prob(w).log().mean()
        losses.append(loss.item())
        loss.backward();opt.step()
    if not np.isfinite(losses).all():raise ValueError('nonfinite loss')
    return w.detach().numpy(),np.asarray(losses)

def probabilities(dest,arm,w,symmetrize=False):
    """Return all unshifted endpoint probabilities. For the permutation law also
    return the MAP-world distribution. Tied request IDs draw the same image.
    """
    theta=torch.as_tensor(w,dtype=DT)
    tab=np.asarray(list(dest.values),dtype=np.int64).reshape(3,7,7)
    if arm=='template':
        if symmetrize:raise ValueError('no underlying shared map')
        return theta.softmax(-1).numpy(),np.empty(0),np.empty(0)
    if arm=='permutation':
        perms=np.asarray(C.MAPS,dtype=np.int64)
        choice=torch.nn.functional.one_hot(torch.tensor(perms),7).to(DT).reshape(-1,49)
        q=(choice@theta.flatten()).softmax(0).numpy()
        if symmetrize:
            T=tab[C.operations(dest)['plus']-7];pos={m:j for j,m in enumerate(C.MAPS)}
            avg=np.zeros_like(q)
            for r in C.N:
                idx=[pos[tuple(row)]for row in T[perms,r]]
                avg[idx]+=q/7
            q=avg
        singles=(q@choice.numpy()).reshape(7,7)
        def cell(o,i,j):
            return np.bincount(tab[o,perms[:,i],perms[:,j]],weights=q,minlength=7)
    elif arm=='independent':
        if symmetrize:raise ValueError('no permutation law')
        q=np.empty(0);singles=theta.softmax(-1).numpy()
        def cell(o,i,j):
            mass=np.diag(singles[i])if i==j else np.outer(singles[i],singles[j])
            return np.bincount(tab[o].flatten(),weights=mass.flatten(),minlength=7)
    else:raise ValueError('bad model')
    ans=np.asarray([[[cell(o,i,j)for j in C.N]for i in C.N]for o in range(3)])
    assert np.max(np.abs(ans.sum(-1)-1))<1e-10
    return ans,q,singles
def dist(dest,add,raw,c):
    i,j,o,r=c;arr=np.zeros(7)
    for v,p in enumerate(raw[o-7,i,j]):arr[dest.transition(v,r,add)]=p
    return arr
def credible95(p):
    s=np.sort(p)[::-1]
    return frozenset(np.flatnonzero(p>=s[np.searchsorted(np.cumsum(s),.95)]-1e-12))

