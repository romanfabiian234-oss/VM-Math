"""Matched-resource directional pointer control: later slot logits see earlier slots."""
import argparse
from pathlib import Path
import torch
from torch import nn
import train_tat_plan_v124 as v

class Conditional(v.Model):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.Linear(v.Q+4*v.FEAT,47),nn.Tanh(),nn.Linear(47,24))
        self.second=nn.Linear(4+v.FEAT,4,bias=False)
        self.third=nn.Linear(8+2*v.FEAT,4,bias=False)
    def forward(self,q,x,keep):
        a,b,c,d,p,r,z=super().forward(q,x,keep)
        chosen=x.gather(1,keep[:,:,None].expand(-1,-1,v.FEAT))
        def features(logits):
            prob=logits.softmax(-1)
            return torch.cat((prob,(prob[...,None]*chosen).sum(1)),1)
        first=features(p)
        r=r+self.second(first)
        last_input=features(r)
        z=z+self.third(torch.cat((first,last_input),1))
        return a,b,c,d,p,r,z

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','train'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--fold',type=int,choices=(0,1,2),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    v.Model=Conditional
    v.__file__=__file__  # checkpoints bind this intervention's source
    v.run(p.parse_args())
