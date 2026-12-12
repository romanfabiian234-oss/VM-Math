"""Research-only minimal-pair curriculum for two-slot semantic_public.
No role or function labels are provided at inference. A sibling is only a
contrastive *negative*: the ordinary true target is never replaced.
"""
from collections import Counter
import torch
import numpy as np
import d12xa_semantic_public as S
V=S.V;B=S.B
ARMS=('repetition','plain','rotate','sibling')
def targets(r):
    return V.key(r[4],r[1][0])
def alternate(rows):
    keys=np.array([targets(r)for r in rows])
    even,odd=keys[::2],keys[1::2]
    if len(even)!=len(odd)or np.any(even==odd):raise ValueError('paired data expected')
    # Preserve the entire label histogram, not just the number of foils.
    for k in range(1,len(even)):
        if (even!=np.roll(odd,k)).all():
            return np.column_stack((np.roll(odd,k),np.roll(even,-k))).ravel()
    raise ValueError('no valid derangement')
def donors(rows,pairs):
    used=Counter();repeated=[]
    for r in pairs:
        def cost(i):
            s=rows[i]
            return (r[4]!=s[4],targets(r)!=targets(s),used[i],abs(len(r[0])-len(s[0])),i)
        i=min(range(len(rows)),key=cost)
        used[i]+=1;repeated.append(rows[i])
    if Counter(r[4]for r in repeated)!=Counter(r[4]for r in pairs):raise ValueError('missing requested family')
    return repeated
def fit(rows,aux,pairs,mode):
    if mode not in ARMS:raise ValueError(mode)
    added=donors(rows,pairs)if mode=='repetition'else pairs
    data=S.tensor(rows+added);w=S.initialize(data)
    optim=torch.optim.Adam(w,lr=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=S.STEPS,eta_min=.0005)
    if mode in ('rotate','sibling'):
        keys=np.array([targets(r)for r in pairs])
        negatives=alternate(pairs)if mode=='rotate'else keys.reshape(-1,2)[:,::-1].ravel()
        assert (keys!=negatives).all()and sorted(keys)==sorted(negatives)
        neg=torch.tensor(negatives[:,None]==S.LABELS)
        pos=data[-1][len(rows):]
    history=[]
    for step in range(S.STEPS):
        optim.zero_grad(set_to_none=True)
        value=S.objective(w,data,aux)
        if mode in ('rotate','sibling'):
            z=S.forward(w,data)[0][len(rows):]
            # Log class mass of the two candidate functions. Constant prior is
            # identical across all arms, regardless of path cardinality.
            good=z.masked_fill(~pos,-torch.inf).logsumexp(1)
            foil=z.masked_fill(~neg,-torch.inf).logsumexp(1)
            value=value+torch.nn.functional.softplus(foil-good).sum()
        value.backward()
        if not torch.isfinite(value):raise ArithmeticError('unbounded')
        optim.step();sched.step();history.append(float(value.detach()))
    return [p.detach()for p in w],dict(first=history[0],last=history[-1],digest=B.fingerprint(history))
