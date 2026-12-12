"""Soft response features around the two-slot class model. No values in encoder.
When fitting public records, first validate target equivalence as in
d12xa_semantic_public.train. Class mass and signed exact decoding unchanged."""
import torch
import numpy as np
from functools import lru_cache
import d12xa_semantic_public as S
import d12xa_effects as E
B=S.B;U=S.U;V=S.V
@lru_cache(maxsize=5)
def stencil(n):
    table=E.lookup(n)
    order=[(None,p)for p in B.lattice(n)]if n>=3 else S.SPACE
    nodes,edges=zip(*(table[k]for k in order))
    return tuple(torch.tensor(x,dtype=torch.float64).flatten(1).T.contiguous()for x in (nodes,edges))
def inputs(view,mode):
    nodes=[];edges=[]
    if mode not in ('aligned','misbound'):raise ValueError('unsupported mode')
    for t,ns in view:
        n=len(ns);d,x,r=U.cue(t,'bound')
        offset=(1+int(B.fingerprint(t),16)%(n-1))if mode=='misbound'else 0
        order=[(i+offset)%n for i in range(n)]
        nodes.append([x[j]for j in order])
        edges.append([r[i*max(3,n)+j]for i in order for j in order])
    return tuple(torch.tensor(x,dtype=torch.float64)for x in (nodes,edges))
def terms(x,w):
    a,b=stencil(x[0].shape[1])
    return .35*((x[0]@w[-2]).flatten(1)@a+(x[1]@w[-1]).flatten(1)@b)
def loss(w,main,primary,auxes):
    logits,roles=S.forward(w,main)
    logits=logits+terms(primary,w)
    g=main[-1]
    nll=(logits.logsumexp(1)-logits.masked_fill(~g,-torch.inf).logsumexp(1)).sum()
    bind=torch.nn.functional.cross_entropy(roles,main[-2],reduction='sum')
    support=0.
    for (n,x,q,truth),features in auxes:
        p=U.G.forward(x,w,n)+q@w[3]+terms(features,w)
        support+=(p.logsumexp(1)-p.masked_fill(~truth,-torch.inf).logsumexp(1)).sum()
    return nll+.35*bind+support+2*sum(m.square().sum()for m in w)
def fit(rows,physical,mode):
    data=S.tensor(rows);w=S.initialize(data)
    main=inputs([(r[0],r[2])for r in rows],mode)
    w.extend(torch.zeros(f.shape[-1],k,requires_grad=True,dtype=torch.float64)for f,k in zip(main,(17,9)))
    extra=S.aux_pack(physical)
    aux=[(pack,inputs([(r[0],r[2])for r in physical if len(r[2])==pack[0]],mode))for pack in extra]
    opt=torch.optim.Adam(w,lr=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=S.STEPS,eta_min=.0005)
    losses=[]
    for _ in range(S.STEPS):
        opt.zero_grad(set_to_none=True);value=loss(w,data,main,aux)
        value.backward()
        if not torch.isfinite(value):raise ArithmeticError('nonfinite')
        opt.step();sched.step();losses.append(float(value.detach()))
    return [p.detach()for p in w],dict(first=losses[0],last=losses[-1],digest=B.fingerprint(losses))
def infer(w,view,mode):
    logits,bind=S.forward(w,S.tensor([(t,)for t,ns in view],False))
    logits=logits+terms(inputs(view,mode),w)
    results=[]
    for z,b,(t,ns)in zip(logits.numpy(),bind.numpy(),view,strict=True):
        masks=[]
        for h in V.FAMILIES:
            atom=ns[h]if h<2 else h
            masks.append(S.execute_all(ns+(atom,))[1])
        score=np.where(np.concatenate(masks),z,-np.inf)
        prob=np.exp(score-score.max())
        idx=int(np.bincount(S.LABELS,weights=prob/prob.sum()).argmax())
        h,p=S.SPACE[int(np.where(S.LABELS==idx,prob,-1).argmax())]
        val=V.evaluate(h,p,*ns)
        if val is None or V.key(h,p)!=idx:raise ArithmeticError('illegal prediction')
        results.append((idx,h,val,V.FAMILIES[int(b.argmax())]))
    return results
