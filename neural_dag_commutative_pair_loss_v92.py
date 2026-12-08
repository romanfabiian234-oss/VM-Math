"""Joint operand order marginal only for verified commutative operators."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from neural_grounded_dag_v79 import MAX_STEPS,OPS

COMMUTATIVE=frozenset(OPS.index(x) for x in ("+","*"))


def pair_nll(joint,left,right,op,valid,*,marginal=True):
    """Unscaled pair NLL: the trainer keeps the original .5 head coefficient."""
    if (not isinstance(joint,torch.Tensor) or joint.ndim!=4
            or joint.shape[-1]!=joint.shape[-2] or not joint.is_floating_point()
            or valid.shape!=joint.shape or valid.dtype!=torch.bool or type(marginal) is not bool):
        raise ValueError("expected joint logits and legal pairs [B,T,N,N]")
    b,t,n,_=joint.shape
    raw=n-MAX_STEPS
    if not 1<=t<=MAX_STEPS or not 1<=raw<=16:
        raise ValueError("invalid V90 raw/prior slot lattice")
    labels=(left,right,op)
    if any(y.shape!=(b,t) or y.dtype!=torch.long for y in labels):
        raise ValueError("expected packed operand/operator class labels")
    left,right,op=(y.to(joint.device) for y in labels)
    valid=valid.to(joint.device)
    previous=(torch.arange(MAX_STEPS,device=joint.device)[None]<torch.arange(t,device=joint.device)[:,None])
    possible=torch.cat((torch.ones((t,raw),dtype=torch.bool,device=joint.device),previous),dim=1)
    structural=possible[:,:,None]&possible[:,None,:]
    if (valid&~structural[None]).any():
        raise ValueError("valid pair mask includes future reference")
    keep=op!=-1
    if not torch.equal(keep,left!=-1) or not torch.equal(keep,right!=-1):
        raise ValueError("both ports and the authored operator must be supplied together")
    a,b0,o=left[keep],right[keep],op[keep]
    stats=dict(labeled_pairs=len(o),canonical_exact=0,equivalent_exact=0,
               commutative_distinct_pairs=0,commuted_valid_pairs=0,
               marginalized_pairs=0,pair_nll=0.,canonical_pair_ce=0.)
    if not len(o):
        return joint.reshape(-1)[:0].sum(),stats
    if not ((0<=a)&(a<n)&(0<=b0)&(b0<n)&(0<=o)&(o<len(OPS))).all():
        raise ValueError("typed pointer or operator outside label inventory")
    raw_scores=joint[keep].flatten(1);allowed=valid[keep].flatten(1)
    canon=a*n+b0; reverse=b0*n+a
    if not allowed.gather(1,canon[:,None]).all() or not torch.isfinite(raw_scores[allowed]).all():
        raise ValueError("canonical operand pair is unavailable or nonfinite")
    scores=raw_scores.masked_fill(~allowed,float("-inf"))
    commutative=torch.zeros_like(a,dtype=torch.bool)
    for cls in COMMUTATIVE:commutative|=(o==cls)
    distinct=commutative&(a!=b0)
    alternate=distinct&allowed.gather(1,reverse[:,None]).squeeze(-1)
    canonical_ce=F.cross_entropy(scores,canon)
    if marginal and alternate.any():
        lp=scores.log_softmax(-1)
        c=lp.gather(1,canon[:,None]).squeeze(-1)
        r=lp.gather(1,reverse[:,None]).squeeze(-1)
        # Probability union, not average: the two orders are disjoint values
        # of the same categorical distribution. Never double count repeats.
        best=torch.logaddexp(c,r.masked_fill(~alternate,float("-inf")))
        loss=-best.mean()
    else:
        loss=canonical_ce
    with torch.no_grad():
        peak=scores.argmax(-1)
        exact=peak==canon
        stats.update(canonical_exact=int(exact.sum()),
                     equivalent_exact=int((exact|(alternate&(peak==reverse))).sum()),
                     commutative_distinct_pairs=int(distinct.sum()),commuted_valid_pairs=int(alternate.sum()),
                     marginalized_pairs=int(alternate.sum()) if marginal else 0,pair_nll=float(loss),
                     canonical_pair_ce=float(canonical_ce))
    return loss,stats


commutative_pair_loss=pair_nll
