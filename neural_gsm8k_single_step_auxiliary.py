"""Single-operation auxiliary supervision over unchanged two-step planner heads."""
from __future__ import annotations

from itertools import product

import torch
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import OPS


def _plan(value,n=None):
    if not isinstance(value,(tuple,list)) or len(value)!=3:
        raise ValueError("expected [initial,operator,operand]")
    a,o,b=value
    if (type(a) is not int or type(b) is not int or min(a,b)<0 or a==b
            or o not in OPS or (n is not None and max(a,b)>=n)):
        raise ValueError("invalid one-step operator or repeated/out-of-range source")
    return a,o,b


def targets(plans,num_counts=None):
    """Training-only labels; preserve the distinct physical positions."""
    plans=list(plans)
    if not plans:
        raise ValueError("empty training target batch")
    counts=[None]*len(plans) if num_counts is None else list(num_counts)
    if len(counts)!=len(plans) or any(x is not None and (type(x) is not int or x<2) for x in counts):
        raise ValueError("invalid physical source counts")
    pa,op,pb=zip(*(_plan(p,n) for p,n in zip(plans,counts)))
    return {"initial":torch.tensor(pa,dtype=torch.long),
            "operand1":torch.tensor(pb,dtype=torch.long),
            "op1":torch.tensor([OPS.index(v) for v in op],dtype=torch.long)}


def training_loss(logits,prepared,*,num_mask=None):
    """Same per-domain normalization as two-step: mean pointer CE + mean op CE."""
    p,q,r=(logits[k] for k in ("initial","operand1","op1"))
    if p.ndim!=2 or q.shape!=p.shape or r.shape!=(len(p),len(OPS)) or not len(p):
        raise ValueError("unexpected planner output shape")
    dev=p.device
    a,b,o=(prepared[k].to(dev) for k in ("initial","operand1","op1"))
    if any(x.dtype!=torch.long or x.shape!=(len(p),) for x in (a,b,o)):
        raise ValueError("invalid one-step target tensors")
    if not ((a>=0)&(b>=0)&(a!=b)&(a<p.shape[1])&(b<p.shape[1])&(o>=0)&(o<len(OPS))).all():
        raise ValueError("invalid target indices")
    if num_mask is not None:
        if num_mask.shape!=p.shape or num_mask.dtype!=torch.bool:
            raise ValueError("incompatible source mask")
        num_mask=num_mask.to(dev)
        if not (num_mask.gather(1,a[:,None])&num_mask.gather(1,b[:,None])).all():
            raise ValueError("target points to padding")
    return (F.cross_entropy(p,a)+F.cross_entropy(q,b))*.5+F.cross_entropy(r,o)


def choose(logits,num_count=None,*,row=0):
    """Maximum feasible distinct raw-source score; never evaluate a plan."""
    if type(row) is not int or row<0:
        raise ValueError("invalid row")
    def vec(name):
        v=logits[name]
        if v.ndim==2:
            if row>=len(v):raise ValueError("row outside batch")
            v=v[row]
        if v.ndim!=1 or not v.is_floating_point() or not torch.isfinite(v).all():
            raise ValueError("invalid planner logits")
        return v.detach().cpu().tolist()
    p,q,o=(vec(k) for k in ("initial","operand1","op1"))
    if len(p)!=len(q) or len(o)!=len(OPS):
        raise ValueError("unexpected planner output width")
    n=len(p) if num_count is None else num_count
    if type(n) is not int or not 0<=n<=len(p):
        raise ValueError("invalid public source count")
    valid=[j for j in range(n) if min(p[j],q[j])>-1e8]
    out=dict(plan=None,status="refused",reason="too_few_distinct_sources",
             combinations_considered=0,combinations_scored=0,physical_numeric_slots=len(valid))
    if len(valid)<2:
        return out
    a=sorted(valid,key=lambda j:(-p[j],j))[:2]
    b=sorted(valid,key=lambda j:(-q[j],j))[:2]
    # At most one alternative can be blocked by the other pointer, hence
    # retaining two per head preserves the optimal distinct pair.
    best=None
    for i,j in product(a,b):
        out["combinations_considered"]+=1
        if i==j:continue
        out["combinations_scored"]+=1
        rank=(-(p[i]+q[j]),i,j)
        if best is None or rank<best:best=rank
    _,i,j=best
    op=OPS[max(range(len(o)),key=lambda k:(o[k],-k))]
    return {**out,"status":"selected","reason":"distinct_sources","plan":[i,op,j]}


def equivalent(a,b):
    """Offline exact structural credit; never equal-answer credit."""
    if a is None or b is None:
        return False
    p,op,q=_plan(a)
    i,other,j=_plan(b)
    return op==other and ((p,q)==(i,j) or (op in ("+","*") and (p,q)==(j,i)))


one_step_targets=targets
one_step_loss=training_loss
choose_one_step=choose
