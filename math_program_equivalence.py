"""Structural AC equivalence and matched soft-min loss for two-step programs."""
from __future__ import annotations

from itertools import permutations
import math

import torch
from torch.nn import functional as F

OPS=("+","-","*")
POINTERS=("initial","operand1","operand2")
OPTARGETS=("op1","op2")


def _plan(plan):
    if not isinstance(plan,(list,tuple)) or len(plan)!=5:
        raise ValueError("expected [initial,op1,step1,op2,step2]")
    i,a,j,b,k=plan
    if (a not in OPS or b not in OPS or any(type(x) is not int or x<0 for x in (i,j,k))
            or len({i,j,k})!=3):
        raise ValueError("invalid or reused physical program pointer")
    return i,a,j,b,k


def _node(op,*children):
    if op in ("+","*"):
        items=[]
        for child in children:
            if child[:2]==("op",op):
                items.extend(child[2])
            else:
                items.append(child)
        children=tuple(sorted(items))
    # Noncommutative subtraction preserves child order and has no flattening.
    return ("op",op,tuple(children))


def canonical(plan):
    i,a,j,b,k=_plan(plan)
    return _node(b,_node(a,("leaf",i),("leaf",j)),("leaf",k))


def equivalents(plan):
    """Check exactly six physical permutations with the fixed operator pair."""
    plan=_plan(plan)
    i,a,j,b,k=plan
    ref=canonical(plan)
    variants=[plan]
    for x,y,z in permutations((i,j,k)):
        p=(x,a,y,b,z)
        if p!=plan and canonical(p)==ref:
            variants.append(p)
    return tuple(variants)


equivalent_programs=equivalents


def prepare_targets(plans):
    """Training-only fixed-width Tensor pack; padding repeats the ordered plan."""
    ptr=[];ops=[];valid=[]
    for plan in plans:
        variants=equivalents(plan)
        p=[(i,j,k) for i,_,j,_,k in variants]
        ptr.append(p+[p[0]]*(6-len(p)))
        ops.append((OPS.index(variants[0][1]),OPS.index(variants[0][3])))
        valid.append([True]*len(p)+[False]*(6-len(p)))
    if not ptr:
        raise ValueError("empty batch of training targets")
    return {"pointers":torch.tensor(ptr,dtype=torch.long),
            "operators":torch.tensor(ops,dtype=torch.long),
            "variant_mask":torch.tensor(valid,dtype=torch.bool)}


def training_loss(logits,prepared,*,mode="equivalence",temperature=1.):
    """Normalized log-mean-exp soft minimum of the original per-plan loss.

    This is an objective over structural variants, not joint probabilities.
    Singleton-only batches run exactly the original CE operations.
    """
    if mode not in ("equivalence","ordered"):
        raise ValueError("unknown objective")
    if (type(temperature) not in (float,int)
            or not math.isfinite(temperature) or temperature<=0):
        raise ValueError("temperature must be finite and positive")
    ptr=[logits[k] for k in POINTERS]
    op=[logits[k] for k in OPTARGETS]
    dev=ptr[0].device
    p=prepared["pointers"].to(device=dev)
    o=prepared["operators"].to(device=dev)
    mask=prepared["variant_mask"].to(device=dev)
    b=len(p)
    if (b==0 or p.dtype!=torch.long or p.shape!=(b,6,3)
            or o.dtype!=torch.long or o.shape!=(b,2)
            or mask.dtype!=torch.bool or mask.shape!=(b,6)
            or not mask[:,0].all()):
        raise ValueError("invalid prepared structural target format")
    if (any(x.ndim!=2 or x.shape[0]!=b for x in ptr)
            or any(x.shape!=(b,len(OPS)) for x in op)):
        raise ValueError("unexpected planner tensor shape")
    if mode=="ordered" or not mask[:,1:].any():
        return sum(F.cross_entropy(x,p[:,0,j]) for j,x in enumerate(ptr))/3 + sum(
            F.cross_entropy(x,o[:,j]) for j,x in enumerate(op))/2

    lp=[-x.log_softmax(-1).gather(1,p[:,:,j]) for j,x in enumerate(ptr)]
    lo=[-x.log_softmax(-1).gather(1,o[:,j:j+1]) for j,x in enumerate(op)]
    loss=sum(lp)/3+sum(lo)/2
    # Subtract each best valid loss to avoid overflow for small temperatures.
    best=loss.masked_fill(~mask,float("inf")).amin(1,keepdim=True)
    shift=-(loss-best)/temperature
    shift=shift.masked_fill(~mask,float("-inf"))
    return (best[:,0]-temperature*(shift.logsumexp(1)-mask.sum(1).to(loss.dtype).log())).mean()
