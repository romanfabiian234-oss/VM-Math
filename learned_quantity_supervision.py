"""Training-only dimensions and roles; no constraint on the answer path."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.typed_quantities.generate import DIMS,ROLES


class QuantityHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.dim=nn.Linear(width,5*len(DIMS))
        self.role=nn.Linear(width,len(ROLES))

    def forward(self,x):
        return self.dim(x).unflatten(-1,(len(DIMS),5)),self.role(x)


def prefix_mask(pred,op,left,right):
    moves,lhs,rhs=(x.argmax(-1) for x in pred)
    lx=left.gather(-1,lhs.unsqueeze(-1)).squeeze(-1)
    ry=right.gather(-1,rhs.unsqueeze(-1)).squeeze(-1)
    other_left=left.gather(-1,rhs.unsqueeze(-1)).squeeze(-1)
    other_right=right.gather(-1,lhs.unsqueeze(-1)).squeeze(-1)
    symmetric=((op==0)|(op==2))&other_left&other_right
    accepted=(moves==op)&(op>=0)&(op<4)&((lx&ry)|symmetric)
    return accepted.to(torch.int64).cumprod(dim=1).bool()


def loss(net,states,prefix,targets,*,linked):
    actual,updates=states
    actual_dims,actual_roles,step_dims,step_roles=targets
    output=[]
    for x,d,r,valid in ((actual,actual_dims,actual_roles,actual_roles>=0),
                         (updates,step_dims,step_roles,(step_roles>=0)&prefix)):
        if not bool(valid.any()):
            continue
        sd,sr=net.unit_head(x[valid] if linked else x[valid].detach())
        dim=F.cross_entropy(sd.flatten(0,1),d[valid].flatten())
        role=F.cross_entropy(sr,r[valid])
        output.append((dim+role)*.5)
    if not output:
        raise ValueError("typed batches must have at least one observed unit")
    return sum(output)/len(output)
