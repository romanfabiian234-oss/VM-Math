"""A side objective for pre-action representations; never called at inference."""
import torch
from torch import nn
from torch.nn import functional as F


class RationaleObserver(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.query=nn.Linear(width,width,bias=False)

    def forward(self,hidden,options):
        h=F.normalize(self.query(hidden),dim=-1)
        return 6*torch.einsum("bd,bkd->bk",h,F.normalize(options,dim=-1))


def preceding_good(pred,gold):
    """Strict ordered gold aliases, with a one-step shift to avoid hindsight."""
    op,left,right=gold
    po,pl,pr=(x.argmax(-1) for x in pred)
    hits=(po==op)&(op>=0)&(op<4)
    hits=hits&left.gather(-1,pl.unsqueeze(-1)).squeeze(-1)&right.gather(-1,pr.unsqueeze(-1)).squeeze(-1)
    at=torch.cat((torch.ones_like(hits[:,:1]),hits[:,:-1]),dim=1)
    return at.to(torch.int64).cumprod(1).bool()&(op>=0)&(op<4)


def observer_loss(observer,states,eligible,entries,targets,*,linked):
    """Score a matched candidate pair at every valid annotated step."""
    batches,steps,order=entries
    mask=eligible[batches,steps]
    if not bool(mask.any()):
        return None,0
    h=states[batches[mask],steps[mask]]
    h=h if linked else h.detach()
    s=observer(h,targets[mask].detach())
    return F.cross_entropy(s,order[mask]),int(mask.sum())
