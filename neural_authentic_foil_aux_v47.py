"""External exact two-action plan supervision across physical numeric foils."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import OPS

_POINTERS=("initial","operand1","operand2")
_OPERATORS=("op1","op2")


def foil_targets(plans):
    """Train-only, exact five-field labels; None rows have no supervision."""
    out={k:[] for k in (*_POINTERS,*_OPERATORS)}
    for row in plans:
        plan=row["plan"] if isinstance(row,dict) else row
        if plan is None:
            for values in out.values():values.append(-1)
            continue
        if not isinstance(plan,(tuple,list)) or len(plan)!=5:
            raise ValueError("expected exact two-action plan")
        i,p,j,q,k=plan
        if (any(type(a) is not int or a<0 for a in (i,j,k))
                or len({i,j,k})!=3 or p not in OPS or q not in OPS):
            raise ValueError("invalid or duplicated verified physical source")
        for name,value in zip(out,(i,j,k,OPS.index(p),OPS.index(q))):
            out[name].append(value)
    return {k:torch.tensor(v,dtype=torch.long) for k,v in out.items()}


def foil_loss(logits,plans_or_targets,*,num_mask,row_mask=None,
              allowed_counts=(3,4,5),op_weight=1.):
    """Per-domain CE on actual predicted depth/pointers/operators.

    Count filters isolate an offline training arm; count never enters the
    model, inference or the depth target other than balanced row selection.
    """
    if (not isinstance(allowed_counts,(tuple,list,set)) or not allowed_counts
            or any(type(n) is not int or n not in (3,4,5) for n in allowed_counts)
            or type(op_weight) not in (float,int) or not math.isfinite(op_weight) or op_weight<0):
        raise ValueError("invalid authentic auxiliary configuration")
    dp=logits["depth_logits"]
    pp=[logits[k] for k in _POINTERS]
    oo=[logits[k] for k in _OPERATORS]
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("expected actual raw physical number mask")
    b,w=num_mask.shape
    if (dp.shape!=(b,2) or any(z.shape!=(b,w) for z in pp)
            or any(z.shape!=(b,len(OPS)) for z in oo)
            or any(not v.is_floating_point() or v.device!=dp.device for v in [dp,*pp,*oo])):
        raise ValueError("incompatible two-action planner outputs")
    device=dp.device
    masks=num_mask.to(device)
    if row_mask is None:
        scope=torch.ones(b,dtype=torch.bool,device=device)
    elif row_mask.shape==(b,) and row_mask.dtype==torch.bool:
        scope=row_mask.to(device)
    else:
        raise ValueError("invalid row scope")
    pack=plans_or_targets if isinstance(plans_or_targets,dict) else foil_targets(plans_or_targets)
    values=[pack[k].to(device) for k in (*_POINTERS,*_OPERATORS)]
    if any(v.dtype!=torch.long or v.shape!=(b,) for v in values):
        raise ValueError("invalid two-action target tensors")
    counts=masks.sum(-1)
    eligible=torch.zeros_like(scope)
    for n in sorted(set(allowed_counts)):eligible|=(counts==n)
    labels=torch.stack(values,dim=1)
    present=labels!=-1
    if (scope&eligible&(present.any(-1)!=present.all(-1))).any():
        raise ValueError("partially specified verified gold plan")
    active=scope&eligible&present.all(-1)
    n=int(active.sum())
    metrics={"rows":b,"supervised_rows":n,"excluded_rows":b-n,
             "actual_visible_3":int((scope&(counts==3)).sum()),
             "actual_visible_4":int((scope&(counts==4)).sum()),
             "actual_visible_5":int((scope&(counts==5)).sum()),
             "supervised_visible_3":int((active&(counts==3)).sum()),
             "supervised_visible_4":int((active&(counts==4)).sum()),
             "supervised_visible_5":int((active&(counts==5)).sum()),
             "depth_exact":0,"initial_exact":0,"operand1_exact":0,"operand2_exact":0,
             "all_pointers_exact":0,"op1_exact":0,"op2_exact":0,"both_ops_exact":0,
             "exact_plan":0,"full_exact":0,"depth_ce":0.,"pointer_ce":0.,"op_ce":0.,"loss":0.,
             "teacher_forcing":False}
    if not n:
        return sum(z.reshape(-1)[:0].sum() for z in [dp,*pp,*oo]),metrics
    a=labels[active]; m=masks[active]
    lhs,r1,r2,p,q=a.unbind(-1)
    if not ((a[:,:3]>=0)&(a[:,:3]<w)).all() or not ((a[:,3:]>=0)&(a[:,3:]<len(OPS))).all():
        raise ValueError("verified sources or operators outside physical class space")
    if (lhs==r1).any() or (lhs==r2).any() or (r1==r2).any():
        raise ValueError("verified plan reuses a numeric source")
    if not m.gather(1,a[:,:3]).all():
        raise ValueError("verified plan points to padding")
    ps=[z[active] for z in pp]
    os=[z[active] for z in oo]; zz=dp[active]
    if not all(torch.isfinite(z[m]).all() for z in ps) or not all(torch.isfinite(z).all() for z in [zz,*os]):
        raise ValueError("nonfinite active authentic planner predictions")
    ps=[z.masked_fill(~m,float("-inf")) for z in ps]
    depth_target=torch.zeros_like(lhs)
    ld=F.cross_entropy(zz,depth_target)
    lp=sum(F.cross_entropy(z,a[:,i]) for i,z in enumerate(ps))/3
    lo=sum(F.cross_entropy(z,a[:,i+3]) for i,z in enumerate(os))/2
    loss=ld+lp+op_weight*lo
    with torch.no_grad():
        d=zz.argmax(-1)==0
        pi=[z.argmax(-1)==a[:,i] for i,z in enumerate(ps)]
        oi=[z.argmax(-1)==a[:,i+3] for i,z in enumerate(os)]
        pf=pi[0]&pi[1]&pi[2];of=oi[0]&oi[1];exact=pf&of
        metrics.update(depth_exact=int(d.sum()),initial_exact=int(pi[0].sum()),
                       operand1_exact=int(pi[1].sum()),operand2_exact=int(pi[2].sum()),
                       all_pointers_exact=int(pf.sum()),op1_exact=int(oi[0].sum()),
                       op2_exact=int(oi[1].sum()),both_ops_exact=int(of.sum()),
                       exact_plan=int(exact.sum()),full_exact=int((exact&d).sum()),
                       depth_ce=float(ld),pointer_ce=float(lp),op_ce=float(lo),loss=float(loss))
    return loss,metrics


authentic_foil_loss=foil_loss
