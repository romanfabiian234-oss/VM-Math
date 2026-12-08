"""Condition the STOP score on an independently learned program-length prior."""
import torch
from torch import nn

from learned_joint_operands import JointFactor
from learned_trace_planner import LIMIT


def hazard_logodds(logits):
    """At action j: log P(length=j) minus log P(length>j), clipped."""
    tail=torch.logcumsumexp(logits.flip(-1),dim=-1).flip(-1)
    before_last=logits[:,:-1]-tail[:,1:]
    raw=torch.cat((before_last,logits.new_full((len(logits),1),6.0)),dim=-1)
    return raw.clamp(-6,6)


class StopHazard(JointFactor):
    def __init__(self,v,linked):
        super().__init__(v,True)
        self.linked=linked
        self.length=nn.Linear(96,LIMIT)
        self.strength=nn.Parameter(torch.tensor(0.0))

    def forward(self,tok,positions,valid,steps,*,with_joint=False,with_length=False):
        _,pool,actual=self.encode(tok,positions,valid)
        dist=self.length(pool)
        bias=self.strength.tanh()*hazard_logodds(dist) if self.linked else None
        output=self.rollout(pool,actual,valid,steps,with_joint=with_joint,stop_bias=bias)
        return (*output,dist) if with_length else output
