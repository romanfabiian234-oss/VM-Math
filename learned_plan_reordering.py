"""Training-only invariance to different topological orders of the same proof."""
from math import log

import torch
from torch.nn import functional as F

from train_constant_planner import CORE


def dependencies(slots):
    nodes={x-CORE for x in slots if x>=CORE}
    if len(nodes)>1 or nodes and any(x<CORE for x in slots):
        return None
    return nodes


def alternative(steps):
    """Return a strictly remapped reverse-tie topological order, or None."""
    n=len(steps)
    if n<3:
        return None
    edges=[]
    for i,(_,a,b) in enumerate(steps):
        x,y=dependencies(a),dependencies(b)
        if x is None or y is None or any(not 0<=k<i for k in x|y):
            return None
        edges.append(x|y)
    transit={n-1}
    for i in reversed(range(n)):
        if i in transit:
            transit.update(edges[i])
    if len(transit)!=n:
        return None
    seen=set()
    order=[]
    while len(order)<n:
        options=[i for i in range(n) if i not in seen and edges[i]<=seen]
        if not options:
            return None
        k=max(options)
        order.append(k)
        seen.add(k)
    if order==list(range(n)) or order[-1]!=n-1:
        return None
    idx={i:j for j,i in enumerate(order)}
    def refs(r):
        return tuple(x if x<CORE else CORE+idx[x-CORE] for x in r)
    out=tuple((steps[i][0],refs(steps[i][1]),refs(steps[i][2])) for i in order)
    return None if out==tuple(steps) else out


def row_loss(op,cube,targets):
    """Same row-normalized objective in both arms; commutative pairs in both."""
    gold,left,right=targets
    s=cube.shape[-1]
    chosen=gold.clamp(0,3)[...,None,None,None].expand(-1,-1,1,s,s)
    scores=cube.gather(2,chosen).squeeze(2)
    allowed=left.unsqueeze(-1)&right.unsqueeze(-2)
    commutes=((gold==0)|(gold==2))[...,None,None]
    allowed=allowed|(commutes&allowed.transpose(-1,-2))
    valid=gold>=0
    observed=valid&(gold<4)
    if bool((observed&~allowed.flatten(-2).any(-1)).any()):
        raise ValueError("missing verified joint operands")
    logits=F.cross_entropy(op.transpose(1,2),gold,reduction="none")
    x=logits.sum(1)/valid.sum(1).clamp_min(1)
    z=scores.flatten(-2)
    local=z.logsumexp(-1)-z.masked_fill(~allowed.flatten(-2),-1e4).logsumexp(-1)
    y=(local*observed).sum(1)/observed.sum(1).clamp_min(1)
    return x+1.2*y


def combined_loss(op,cube,canonical,other,has_other,*,mixture):
    a=row_loss(op,cube,canonical)
    b=row_loss(op,cube,other)
    if not mixture:
        return (a+0.*b).mean()
    marginal=log(2.)-torch.logsumexp(torch.stack((-a,-b)),dim=0)
    return torch.where(has_other,marginal,a).mean()
