"""Training-only value supervision over the actual neural register update."""
import torch
from torch import nn
from torch.nn import functional as F


class RegisterValueHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.value=nn.Linear(width,28)

    def forward(self,h):
        return self.value(h).split((10,10,8),dim=-1)


def regression(head,updates,positions,good,targets,*,linked):
    ids,step=positions
    eligible=good[ids,step]
    k=int(eligible.sum())
    if k==0:
        return None,0
    features=updates[ids[eligible],step[eligible]]
    if not linked:
        features=features.detach()
    logits=head(features)
    return sum(F.cross_entropy(x,targets[eligible,j]) for j,x in enumerate(logits))/len(logits),k
