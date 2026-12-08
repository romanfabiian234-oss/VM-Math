"""Contrastive eligibility only: compare the same numeral under two target groups."""
import torch
from torch.nn.functional import softplus


def paired_binding_loss(logits,eligible,valid,*,margin=0.75):
    """Adjacent rows share a body and have opposite true masks on valid slots."""
    if (logits.ndim!=2 or logits.shape!=eligible.shape or logits.shape!=valid.shape
        or eligible.dtype!=torch.bool or valid.dtype!=torch.bool or len(logits)%2
        or len(logits)==0 or not 0<margin<=3):
        raise ValueError('bad paired group supervision')
    p,q=valid[::2],valid[1::2]
    x,y=eligible[::2],eligible[1::2]
    if not torch.equal(p,q) or (p&(x==y)).any() or not p.any():
        raise ValueError('expected opposite physical group labels on the same body')
    a,b=logits[::2][p],logits[1::2][p]
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('out-of-range group logits')
    direction=2*x[p].to(a.dtype)-1
    return softplus(margin-direction*(a-b)).mean(),int(p.sum())
