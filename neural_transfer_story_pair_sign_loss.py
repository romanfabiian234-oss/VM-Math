"""Training-only matched physical-event counterfactual sign margin."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _events(plan, width, mask=None):
    if plan is None:
        return {}
    if (not isinstance(plan,(tuple,list)) or len(plan)!=5
            or any(type(x) is not int for x in plan)):
        raise ValueError("gold plan must be five integers or None")
    start,op1,k1,op2,k2=plan
    if not 0<=start<width or (mask is not None and not bool(mask[start])):
        raise ValueError("gold opening pointer outside physical candidates")
    observed={}
    for op,j in ((op1,k1),(op2,k2)):
        if op not in (-1,0,1):
            raise ValueError("gold sign outside signed operation alphabet")
        if op==0 and j==-1:
            continue
        if (not 0<=j<width or j==start or j in observed
                or (mask is not None and not bool(mask[j]))):
            raise ValueError("invalid gold event source or source reuse")
        observed[j]=op
    return observed


def _zero(values):
    # Keep a zero-gradient graph connection, without reducing masked logits.
    return values.reshape(-1)[:0].sum()


def pair_sign_loss(sign_logits, plans, pairs=None, *, num_mask=None,
                   margin=1., stable_js_weight=0.):
    """Return unscaled differentiable loss and its predeclared diagnostics.

    Plans and pair matching are TRAIN labels only; the model never receives
    either. Let m = log p(+) - log p(-), equivalently logit(+) - logit(-).
    An event's oriented change is s_A * (m_A - m_B), where s_A is ±1.
    """
    if (not isinstance(sign_logits,torch.Tensor) or sign_logits.ndim!=3
            or sign_logits.shape[-1]!=3 or not sign_logits.is_floating_point()):
        raise ValueError("expected floating sign logits [batch,numerals,3]")
    b,w,_=sign_logits.shape
    if len(plans)!=b:
        raise ValueError("gold plan count differs from batch")
    if (type(margin) not in (int,float) or not math.isfinite(margin) or margin<=0
            or type(stable_js_weight) not in (int,float)
            or not math.isfinite(stable_js_weight) or stable_js_weight<0):
        raise ValueError("invalid margin/neutral weight")
    if num_mask is not None and (num_mask.shape!=(b,w) or num_mask.dtype!=torch.bool):
        raise ValueError("numeric mask must match physical candidate dimensions")
    if pairs is None:
        if b%2:
            raise ValueError("adjacent pairing requires an even batch")
        pairs=[(i,i+1) for i in range(0,b,2)]
    rows=set(); checked=[]
    for pair in pairs:
        if (not isinstance(pair,(list,tuple)) or len(pair)!=2
                or any(type(i) is not int or not 0<=i<b for i in pair)):
            raise ValueError("invalid sibling index pair")
        i,j=pair
        if i==j or i in rows or j in rows:
            raise ValueError("duplicate or self sibling group")
        rows.update((i,j));checked.append((i,j))
    p=[_events(t,w,None if num_mask is None else num_mask[i]) for i,t in enumerate(plans)]
    flips=[]; stable=[]; positive_left=negative_left=0; paired=0
    for a,b0 in checked:
        k=p[a].keys()&p[b0].keys()
        pair_used=False
        for j in sorted(k):
            x,y=p[a][j],p[b0][j]
            if x in (-1,1) and x==-y:
                flips.append((a,b0,j,x))
                pair_used=True;positive_left+=x==1;negative_left+=x==-1
            elif x==y==0:
                stable.append((a,b0,j))
        paired+=pair_used
    flip_loss=_zero(sign_logits);zero_js=_zero(sign_logits)
    mean=None; at_margin=directional=both_sign_correct=0
    if flips:
        aa,bb,jj,ss=zip(*flips)
        l=sign_logits[list(aa),list(jj)].float()
        r=sign_logits[list(bb),list(jj)].float()
        if not torch.isfinite(l).all() or not torch.isfinite(r).all():
            raise ValueError("nonfinite supervised sign logits")
        orientation=torch.tensor(ss,device=l.device)
        change=orientation*((l[:,2]-l[:,0])-(r[:,2]-r[:,0]))
        flip_loss=F.softplus(margin-change).mean()
        mean=float(change.detach().mean())
        at_margin=int((change.detach()>=margin).sum())
        directional=int((change.detach()>0).sum())
        both_sign_correct=int(((l.argmax(-1)==orientation+1)&(r.argmax(-1)==1-orientation)).sum())
    if stable and stable_js_weight>0:
        aa,bb,jj=zip(*stable)
        l=sign_logits[list(aa),list(jj)].float()
        r=sign_logits[list(bb),list(jj)].float()
        if not torch.isfinite(l).all() or not torch.isfinite(r).all():
            raise ValueError("nonfinite stable-neutral logits")
        pl,pr=l.log_softmax(-1),r.log_softmax(-1)
        ref=torch.logsumexp(torch.stack((pl,pr),0),0)-math.log(2.)
        zero_js=((pl.exp()*(pl-ref)).sum(-1)+(pr.exp()*(pr-ref)).sum(-1)).mean()*.5
        zero_js=zero_js.clamp_min(0.)
    total=flip_loss+stable_js_weight*zero_js
    return total,{"sibling_pairs":len(checked),"pairs_with_flips":paired,
                  "flip_events":len(flips),"left_positive_events":positive_left,
                  "left_negative_events":negative_left,"stable_neutral_events":len(stable),
                  "margin":float(margin),"mean_oriented_margin":mean,
                  "at_margin_events":at_margin,"correct_change_direction":directional,
                  "both_signs_correct":both_sign_correct,
                  "flip_loss":float(flip_loss.detach()),"stable_neutral_js":float(zero_js.detach()),
                  "stable_js_weight":float(stable_js_weight),"loss":float(total.detach())}
