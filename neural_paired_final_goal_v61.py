"""Auxiliary pointer ranking for exact same-body final-goal twins."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from neural_final_action_local_v58 import (
    Model as _Local, OPS, action_loss, collate, lexical_candidate_mask, score_row, training_records,
)
from neural_transfer_story import DIGIT,TOKEN


class Model(_Local):
    """Identical V58 local probe in both branches; the loss arm is descriptive."""
    def __init__(self,arm="active"):
        if arm not in ("active","detached"):
            raise ValueError("arm must be active or detached")
        super().__init__("local")
        self.pair_loss_arm=arm


def _pairs(n,pairs):
    if pairs is None:
        if n%2:raise ValueError("adjacent matching requires an even row count")
        pairs=[(i,i+1) for i in range(0,n,2)]
    seen=set();out=[]
    for p in pairs:
        if (not isinstance(p,(list,tuple)) or len(p)!=2
                or any(type(i) is not int or not 0<=i<n for i in p)):
            raise ValueError("invalid twin indices")
        i,j=p
        if i==j or i in seen or j in seen:raise ValueError("reused or identical twin row")
        seen.update((i,j));out.append((i,j))
    return out


def _raw_geometry(row):
    raw=row["prompt"];prefix=row["prefix_value"]
    if not isinstance(raw,str) or not raw.strip() or type(prefix) is not int:
        raise ValueError("invalid raw goal diagnostic")
    scan=list(TOKEN.finditer(raw))
    p=[k for k,t in enumerate(scan[:-1]) if t.group() in (".","!","?")]
    first=p[-1]+1 if p else 0
    if not first or not raw.endswith("?"):
        raise ValueError("paired goal requires an independently delimited body and query")
    start=scan[first].start()
    body,query=raw[:start].strip(),raw[start:].strip()
    given=row.get("body")
    if given is not None and given!=body:
        raise ValueError("given body disagrees with raw prompt")
    return body,query,tuple(t.group() for t in scan if DIGIT.fullmatch(t.group())),prefix


def validate_twins(rows,pairs=None):
    """Offline geometry check of text only; no model inference or answers."""
    pairs=_pairs(len(rows),pairs)
    for i,j in pairs:
        a,b=rows[i],rows[j]
        ba,qa,na,pa=_raw_geometry(a)
        bb,qb,nb,pb=_raw_geometry(b)
        if ba!=bb or qa==qb or na!=nb or pa!=pb:
            raise ValueError("twins must share exact raw body, numeral inventory and true prefix")
        sa=a["final_number_index"];sb=b["final_number_index"]
        if (type(sa) is not int or type(sb) is not int or not 0<=sa<len(na)
                or not 0<=sb<len(na) or sa==sb):
            raise ValueError("twins need different verified physical target slots")
    return pairs


def paired_pointer_loss(pointer_logits_or_output,gold_slots,num_mask,*,pairs=None,
                        margin=1.,weight=1.,arm="active"):
    """Both twins favor their own physical slot over the counterpart's slot."""
    x=(pointer_logits_or_output["pointer_logits"] if isinstance(pointer_logits_or_output,dict)
       else pointer_logits_or_output)
    if (not isinstance(x,torch.Tensor) or x.ndim!=2 or not x.is_floating_point()
            or not isinstance(num_mask,torch.Tensor) or num_mask.shape!=x.shape
            or num_mask.dtype!=torch.bool or arm not in ("active","detached")
            or type(margin) not in (float,int) or not math.isfinite(margin) or margin<0
            or type(weight) not in (float,int) or not math.isfinite(weight) or weight<0):
        raise ValueError("invalid pointer ranking configuration")
    y=torch.as_tensor(gold_slots,device=x.device)
    if y.shape!=(len(x),) or y.dtype!=torch.long:
        raise ValueError("need one integer gold slot per view")
    m=num_mask.to(x.device)
    pairs=_pairs(len(x),pairs)
    zeros=x.reshape(-1)[:0].sum()
    if not pairs:
        return zeros,dict(pairs=0,rank_loss=0.,weighted_loss=0.,
                          both_win=0,one_win=0,both_meet_margin=0,mean_margin=0.,
                          weight=float(weight),target_margin=float(margin))
    aa,bb=zip(*pairs)
    left=x[list(aa)];right=x[list(bb)]
    lm=m[list(aa)];rm=m[list(bb)]
    u=y[list(aa)];v=y[list(bb)]
    n=x.shape[1]
    if (not torch.equal(lm,rm) or not ((u>=0)&(u<n)&(v>=0)&(v<n)&(u!=v)).all()
            or not (lm.gather(1,u[:,None])&lm.gather(1,v[:,None])).all()):
        raise ValueError("paired physical masks/slots are not aligned and distinct")
    if not torch.isfinite(left[lm]).all() or not torch.isfinite(right[rm]).all():
        raise ValueError("nonfinite valid pointer logits")

    def centered(rows,valid):
        z=rows.masked_fill(~valid,0.)
        return z-z.sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)

    l=centered(left,lm);r=centered(right,rm)
    def value(z,i):
        return z.gather(1,i[:,None]).squeeze(1)
    a=value(l,u)-value(l,v)
    b=value(r,v)-value(r,u)
    ranking=(F.softplus(margin-a)+F.softplus(margin-b)).mean()*.5
    weighted=weight*ranking
    if arm=="detached":
        # Add a graph-connected exact zero, leaving the auxiliary gradient off.
        weighted=weighted.detach()+zeros
    with torch.no_grad():
        nwin=(a>0).long()+(b>0).long()
        metrics=dict(pairs=len(pairs),rank_loss=float(ranking),weighted_loss=float(weighted),
                     both_win=int((nwin==2).sum()),one_win=int((nwin==1).sum()),
                     both_meet_margin=int(((a>=margin)&(b>=margin)).sum()),
                     mean_margin=float(((a+b)*.5).mean()),weight=float(weight),target_margin=float(margin))
    return weighted,metrics


pair_rank_loss=paired_pointer_loss
