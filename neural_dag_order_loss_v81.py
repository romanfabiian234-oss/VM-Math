"""Matched authored vs topological-order marginal loss on actual V79 logits."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from neural_grounded_dag_v79 import MAX_STEPS,OPS,targets
from vm_dag_topological_targets_v81 import equivalent_paths

HEADS=("left","right","operator","stop")
WEIGHTS=(.5,.5,1.,.5)
MODE={"authored":"authored","ordered":"authored","detached":"authored",
      "marginal":"marginal","active":"marginal"}


def _key(path):
    return tuple((x["op"],tuple(x["left"]),tuple(x["right"])) for x in path)


def prepare_variants(paths_by_example,num_mask,*,require_complete=True):
    """Pack verified alternatives, authored first, rechecking exact DAG topology."""
    if (not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool
            or type(require_complete) is not bool):
        raise ValueError("invalid physical number mask or completeness flag")
    b=len(num_mask)
    if len(paths_by_example)!=b or b==0:
        raise ValueError("variant sets must match nonempty physical batch")
    groups=[];by=[]
    for bundle in paths_by_example:
        if not isinstance(bundle,(tuple,list)) or not bundle:
            raise ValueError("each sample needs an authored path")
        # Convenience: a bare authored path is expanded by the exact offline
        # topological helper. A supplied alternative set is never guessed.
        if isinstance(bundle[0],dict):
            bundle=equivalent_paths(bundle)
        authored=bundle[0]
        official={_key(p) for p in equivalent_paths(authored)}
        given=[_key(p) for p in bundle]
        if (len(set(given))!=len(given) or not set(given)<=official
                or (require_complete and set(given)!=official)):
            raise ValueError("missing or invalid topological alternatives")
        groups.extend(bundle);by.append(len(bundle))
    n=max(by);pack=targets(groups,num_mask.repeat_interleave(torch.tensor(by,device=num_mask.device),dim=0),
                           allow_same_ref=True)
    out={k:torch.full((b,n,MAX_STEPS),-1,dtype=torch.long,device=num_mask.device) for k in HEADS}
    mask=torch.zeros((b,n),dtype=torch.bool,device=num_mask.device)
    index=0
    for i,count in enumerate(by):
        for k in HEADS:
            out[k][i,:count]=pack[k][index:index+count]
        mask[i,:count]=True
        index+=count
    return {**out,"variant_mask":mask}


def _validate(logits,prepared):
    candidate=logits["candidate_mask"]
    if candidate.dtype!=torch.bool or candidate.ndim!=3 or candidate.shape[1]!=MAX_STEPS:
        raise ValueError("invalid temporal candidate lattice")
    b,t,w=candidate.shape;raw=w-MAX_STEPS
    if (not 1<=raw<=16 or not torch.equal(candidate[:,:,:raw],candidate[:,:1,:raw].expand(-1,t,-1))
            or not torch.equal(candidate[:,:,raw:],(torch.arange(MAX_STEPS,device=candidate.device)[None,:]
                               <torch.arange(MAX_STEPS,device=candidate.device)[:,None])[None].expand(b,-1,-1))):
        raise ValueError("future slots or raw number mask changed")
    enabled=prepared["variant_mask"].to(candidate.device)
    if enabled.ndim!=2 or enabled.shape[0]!=b or enabled.dtype!=torch.bool or not enabled[:,0].all():
        raise ValueError("missing authored variant")
    y={k:prepared[k].to(candidate.device) for k in HEADS}
    keep=y["operator"]!=-1
    if any(x.shape!=(*enabled.shape,t) or x.dtype!=torch.long for x in y.values()):
        raise ValueError("invalid ordered action labels")
    if any(not torch.equal(x!=-1,keep) for x in y.values()) or not torch.equal(keep.any(-1),enabled):
        raise ValueError("variant action masks disagree")
    depth=keep.sum(-1)
    if (not (depth[:,0]>=2).all() or (keep[:,:,1:]&~keep[:,:,:-1]).any()
            or (enabled&(depth!=depth[:,:1])).any()):
        raise ValueError("wrong or inconsistent DAG depth")
    terminal=keep.clone();terminal[:,:,:-1]&=~keep[:,:,1:]
    if not torch.equal(y["stop"][keep],terminal[keep].long()):
        raise ValueError("STOP not at final verified action")
    heads={}
    for k in HEADS:
        z=logits[k+"_logits"]
        want=(b,t,w if k in ("left","right") else len(OPS) if k=="operator" else 2)
        label=y[k][keep]
        if (z.shape!=want or not z.is_floating_point() or z.device!=candidate.device
                or not torch.isfinite(z).all() or not ((0<=label)&(label<z.shape[-1])).all()):
            raise ValueError("invalid model head or target class")
        if k in ("left","right"):
            ref=candidate[:,None].expand(-1,len(enabled[0]),-1,-1)[keep]
            if not ref.gather(1,label[:,None]).all():raise ValueError("ordered operand is unavailable")
            z=z.masked_fill(~candidate,float("-inf"))
        heads[k]=z
    return heads,y,keep,enabled


def order_loss(logits,prepared,*,mode="authored"):
    """V79 weight: mean pointer CE + operator CE + .5 STOP CE."""
    if mode not in MODE:raise ValueError("invalid topological objective arm")
    heads,y,keep,enabled=_validate(logits,prepared)
    k0=keep[:,0]; n=int(k0.sum())
    # Match V79's exact sequence of eager floating operations and reduction
    # in authored and fully singleton cases, not just their real-number form.
    ce=[F.cross_entropy(heads[k][k0],y[k][:,0][k0]) for k in HEADS]
    pointer=(ce[0]+ce[1])/2
    baseline=pointer+ce[2]+.5*ce[3]
    multiplicity=enabled.sum(-1)
    if MODE[mode]=="authored" or not (multiplicity>1).any():
        result=baseline
    else:
        # Weighted per-program joint NLL, not independent per-head marginals.
        # Divide by total executed actions *after* story log-mean-exp.
        per=[]
        for k,v in zip(HEADS,WEIGHTS):
            p=heads[k].log_softmax(-1)[:,None].expand(-1,enabled.shape[1],-1,-1)
            nll=-p.gather(-1,y[k].clamp_min(0)[...,None]).squeeze(-1)
            per.append(nll.masked_fill(~keep,0.).sum(-1)*v)
        scores=-sum(per)
        row=scores.masked_fill(~enabled,float("-inf")).logsumexp(-1)-multiplicity.to(scores.dtype).log()
        result=-row.sum()/n
    with torch.no_grad():
        eq=keep.clone()
        # Start all valid actions as provisionally exact; inactive actions
        # cannot veto a match, but disabled variants never count.
        eq|=~keep
        for k in HEADS:
            eq&=(heads[k].argmax(-1)[:,None]==y[k])|~keep
        accepts=eq.all(-1)&enabled
        metrics=dict(loss=float(result),authored_loss=float(baseline),pointer_ce=float(pointer),
                     operator_ce=float(ce[2]),stop_ce=float(ce[3]),
                     labeled_plans=len(enabled),labeled_actions=n,
                     variants=int(enabled.sum()),ambiguous_rows=int((multiplicity>1).sum()),
                     exact_authored_slots=int(accepts[:,0].sum()),
                     exact_any_equivalent_slots=int(accepts.any(-1).sum()))
    return result,metrics


topological_loss=order_loss
