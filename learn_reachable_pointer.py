"""Change only the training weight of operand targets for stale rollout registers."""
import torch
import torch.nn.functional as F

from audit_reachable_supervision import role
from neural_first_branch import pack


@torch.no_grad()
def stale_labels(pred,rows,metadata,constants,total):
    x=pack(*pred)
    flags=torch.zeros((len(rows),total),dtype=torch.bool)
    n=0
    for i,(trace,(_,_,ref),(seen,expected)) in enumerate(zip(x,rows,metadata,strict=True)):
        diag,_,_,_=role(trace,ref,seen,constants,expected)
        for j,(k,reachable,_) in enumerate(diag):
            if "uses_register" in k:
                n+=1
                flags[i,j]=not reachable
    return flags,n


def row_loss_weighted(op,cube,targets,stale,attenuation):
    """Unchanged type loss and normalization; attenuate only stale pointer labels."""
    gold,l,r=targets
    if not 0<=attenuation<=1 or stale.shape!=gold.shape:
        raise ValueError("inconsistent training loss mask")
    k=cube.shape[-1]
    chosen=cube.gather(2,gold.clamp(0,3)[...,None,None,None].expand(-1,-1,1,k,k)).squeeze(2)
    permitted=l.unsqueeze(-1)&r.unsqueeze(-2)
    comm=((gold==0)|(gold==2))[...,None,None]
    permitted|=comm&permitted.transpose(-1,-2)
    valid=gold>=0
    observed=valid&(gold<4)
    if bool((observed&~permitted.flatten(-2).any(-1)).any()):raise ValueError("bad reference pointers")
    logits=F.cross_entropy(op.transpose(1,2),gold,reduction="none")
    x=logits.sum(1)/valid.sum(1).clamp_min(1)
    z=chosen.flatten(-2)
    ptr=z.logsumexp(-1)-z.masked_fill(~permitted.flatten(-2),-1e4).logsumexp(-1)
    gain=1.-(1.-attenuation)*stale.to(dtype=ptr.dtype)
    y=(ptr*observed*gain).sum(1)/observed.sum(1).clamp_min(1)
    return (x+1.2*y).mean()
