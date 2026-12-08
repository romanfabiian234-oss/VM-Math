"""Training-only chronology-aligned consistency across exact story reorderings."""
from __future__ import annotations

import torch

from neural_temporal_precedence_v34 import (
    Model, anchor_targets,choose_at_depth,choose_dynamic,collate,loss_parts,
    precedence_loss,precedence_targets,targets,training_loss,
)

POINTERS=("initial","operand1","operand2","operand3")
OPERATORS=("op1","op2","op3")


def _js(x,y):
    """Natural-log bounded JS on probabilities, including zero-mass bins."""
    mid=(x+y)*.5
    tiny=torch.finfo(mid.dtype).tiny
    v=((x*(x.clamp_min(tiny).log()-mid.clamp_min(tiny).log())).sum(-1)+
       (y*(y.clamp_min(tiny).log()-mid.clamp_min(tiny).log())).sum(-1))*.5
    return v.clamp_min(0.)


def _align(logits,view,order,visible):
    x=logits[view].float()
    p=x.masked_fill(~visible,float("-inf")).softmax(-1)
    indices=torch.tensor(order,device=x.device,dtype=torch.long)
    unlabelled=visible.clone()
    unlabelled[indices]=False
    # All visible non-event probability is kept in a distinct mass bucket.
    return torch.cat((p[indices],p[unlabelled].sum().reshape(1)))


def consistency_loss(logits,event_orders,depths,num_mask,pairs=None):
    """Symmetric aligned JS; returns scalar and detached group-level receipts.

    The gold chronological ordering is authoritative only for matching
    corresponding physical pointers across TRAIN twins. It never enters the
    model, picks no answer, and no pair is generated from held observations.
    """
    a=logits["anchor_logits"]
    d=logits["depth_logits"]
    if (a.ndim!=2 or num_mask.shape!=a.shape or num_mask.dtype!=torch.bool
            or d.shape!=(len(a),2)):
        raise ValueError("invalid pointer/depth tensors")
    num_mask=num_mask.to(a.device)
    batch,width=a.shape
    if len(event_orders)!=batch or len(depths)!=batch:
        raise ValueError("one order and cutoff required per view")
    if isinstance(depths,torch.Tensor):depths=depths.tolist()
    if pairs is None:
        if batch%2:raise ValueError("adjacent pairing requires even view count")
        pairs=[(i,i+1) for i in range(0,batch,2)]
    pointers=[logits[k] for k in POINTERS]
    ops=[logits[k] for k in OPERATORS]
    if (any(p.shape!=a.shape for p in pointers)
            or any(o.shape!=(batch,3) for o in ops)):
        raise ValueError("incompatible stage logits")
    if any(not torch.isfinite(x).all() for x in [a,d,*pointers,*ops]):
        raise ValueError("nonfinite model confidence")
    stats={k:[] for k in ("pointers","anchor","depth","operators")}
    n_pairs=row_groups=distractor_bins=depth2_pairs=depth3_pairs=0
    pointer_comparisons=operator_comparisons=0
    used=set()
    for q in pairs:
        if (not isinstance(q,(tuple,list)) or len(q)!=2
                or any(type(i) is not int or not 0<=i<batch for i in q)):
            raise ValueError("invalid view pair")
        i,j=q
        if i==j or i in used or j in used:raise ValueError("reused view")
        used.update((i,j))
        n=depths[i]
        if type(n) is not int or n not in (2,3) or depths[j]!=n:
            raise ValueError("paired views must share the same cutoff")
        u,v=event_orders[i],event_orders[j]
        if not all(isinstance(g,(list,tuple)) and len(g)>=n+1 for g in (u,v)) or len(u)!=len(v):
            raise ValueError("chronological maps disagree")
        for idx,order in ((i,u),(j,v)):
            if (any(type(x) is not int or not 0<=x<width for x in order)
                    or len(set(order))!=len(order) or not num_mask[idx,list(order)].all()):
                raise ValueError("invalid chronological physical map")
        other_i=int(num_mask[i].sum())-len(u);other_j=int(num_mask[j].sum())-len(v)
        if other_i!=other_j:
            raise ValueError("same story must preserve its distractor inventory")
        def comp(x):
            return _js(_align(x,i,u,num_mask[i]),_align(x,j,v,num_mask[j]))
        stats["pointers"].append(torch.stack([comp(x) for x in pointers[:n+1]]).mean())
        pointer_comparisons+=n+1
        stats["anchor"].append(comp(a))
        stats["depth"].append(_js(d[i].float().softmax(-1),d[j].float().softmax(-1)))
        stats["operators"].append(torch.stack([_js(x[i].float().softmax(-1),x[j].float().softmax(-1))
                                               for x in ops[:n]]).mean())
        operator_comparisons+=n
        n_pairs+=1; row_groups+=n+2; distractor_bins+=(n+2)*int(other_i>0)
        depth2_pairs+=n==2;depth3_pairs+=n==3
    # Average four semantic group means; depth-3 does not silently reweight
    # the arm. Empty pair batches remain differentiable with zero gradient.
    zero=a.reshape(-1)[:0].sum()
    group={k:torch.stack(values).mean() if values else zero for k,values in stats.items()}
    total=sum(group.values())/len(group)
    return total,{"pairs":n_pairs,"depth2_pairs":depth2_pairs,"depth3_pairs":depth3_pairs,
                  "aligned_numeric_distributions":row_groups,"independent_distractor_bins":distractor_bins,
                  **{k+"_js":float(x.detach()) for k,x in group.items()},
                  "pointers_comparisons":pointer_comparisons,"operators_comparisons":operator_comparisons,
                  "anchor_comparisons":n_pairs,"depth_comparisons":n_pairs,
                  "loss":float(total.detach())}


pick=choose_dynamic
permutation_consistency_loss=consistency_loss
