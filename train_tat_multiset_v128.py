"""Predict an operand multiset jointly, then order its slots."""
import argparse
from itertools import combinations_with_replacement,permutations
from pathlib import Path
import torch
from torch import nn
import train_tat_plan_v124 as v

CANDIDATES=list(combinations_with_replacement(range(4),3))
PERMS=[sorted(set(permutations(i))) for i in CANDIDATES]

class Joint(v.Model):
    def __init__(self):
        super().__init__()
        self.set_head=nn.Sequential(nn.Linear(4*v.FEAT+v.Q,22),nn.Tanh(),nn.Linear(22,len(CANDIDATES)))
        self.register_buffer('sets',torch.tensor(CANDIDATES))
        self.register_buffer('ordered',torch.tensor([p+[p[-1]]*(6-len(p)) for p in PERMS]))
        self.register_buffer('valid',torch.tensor([[i<len(p) for i in range(6)] for p in PERMS]))
    def forward(self,q,x,keep):
        a,b,c,d,u,w,z=super().forward(q,x,keep)
        context=torch.cat((q,x.gather(1,keep[:,:,None].expand(-1,-1,v.FEAT)).flatten(1)),1)
        set_score=self.set_head(context)
        allowed=self.ordered.flatten(0,1)
        joint=(u[:,allowed[:,0]]+w[:,allowed[:,1]]+z[:,allowed[:,2]]).reshape(len(x),-1,6)
        joint=joint.masked_fill(~self.valid,-1e9)
        norm=joint.logsumexp(2)
        # Straightforward structured marginals give gradients through both
        # pathways. At inference use one valid shared joint MAP assignment.
        all_scores=(joint-norm[:,:,None]+set_score[:,:,None]).flatten(1)
        if self.training:
            out=[]
            for j in range(3):
                out.append(torch.stack([all_scores[:,allowed[:,j].eq(i)].logsumexp(1)
                                        for i in range(4)],1))
        else:
            picks=allowed[all_scores.argmax(1)]
            out=[torch.nn.functional.one_hot(picks[:,j],4).to(u.dtype) for j in range(3)]
        return a,b,c,d,*out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','train'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--fold',type=int,choices=(0,1,2),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    v.Model=Joint
    v.__file__=__file__
    v.run(p.parse_args())
