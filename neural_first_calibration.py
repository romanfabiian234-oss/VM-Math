"""Calibrate operation and quantity scores in a single first-action likelihood."""
import torch
from torch import nn
from torch.nn import functional as F

from neural_first_branch import CORE


class FirstCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_operation_scale=nn.Parameter(torch.tensor(.4))
        self.log_pair_scale=nn.Parameter(torch.tensor(0.))
        self.shape=nn.Parameter(torch.zeros(4))
        self.raw_peak=nn.Parameter(torch.zeros(4))
        self.op_bias=nn.Parameter(torch.zeros(4))

    def forward(self,op,pairs):
        valid=pairs.gt(-9000.)
        masked=pairs.masked_fill(~valid,-1e8)
        peak=masked.amax(-1,keepdim=True)
        relative=(masked-peak).masked_fill(~valid,-1e8)
        count=valid.sum(-1).clamp_min(1)
        contrast=relative.logsumexp(-1)-count.log()
        peak_centered=peak.squeeze(-1)-peak.squeeze(-1).mean(-1,keepdim=True)
        loc=(op[:,:4]*self.log_operation_scale.clamp(-3.,3.).exp()+
             self.op_bias+self.shape*contrast+self.raw_peak*peak_centered)
        z=loc[:,:,None]+relative*self.log_pair_scale.clamp(-3.,3.).exp()
        return z.masked_fill(~valid,-1e8).flatten(1)


def partial_action_loss(score,matched):
    if not bool(matched.any(-1).all()):
        raise ValueError("unavailable reference action")
    return (score.logsumexp(-1)-score.masked_fill(~matched,-1e8).logsumexp(-1)).mean()


def labels(rows):
    supported=torch.zeros((len(rows),4*CORE**2),dtype=torch.bool)
    for i,(_,_,steps) in enumerate(rows):
        op,l,r=steps[0]
        targets={(a,b) for a in l for b in r}
        if op in (0,2):
            targets|={(b,a) for a,b in targets}
        choices=[op*CORE**2+a*CORE+b for a,b in targets]
        supported[i,choices]=True
    return supported


def decode(p):
    return torch.stack((p//(CORE**2),(p//CORE)%CORE,p%CORE),-1)
