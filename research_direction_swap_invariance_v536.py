"""Enforce consistency of direct-edge direction under exchange of the two anchor labels."""
import argparse
from pathlib import Path
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_clause_direction_grounding_v535 import TRAIN,archive,synthetic,Net,batch,metrics

NEW=[
    "Completion of {p} lifts a hold on {s} and also on {t}.",
    "{s}, along with {t}, is ineligible during work on {p}.",
    "{s} together with {t} are waiting on a completed {p}.",
    "{p}'s completion serves as the enabling milestone for {s} and {t}.",
    "Only once work on {p} has ended may {s} or {t} commence."
]

def swap(x):
    return torch.where(x==2,3,torch.where(x==3,2,x))

class Edge(Net):
    def __init__(self,d,strict=False):
        super().__init__(d);self.strict=strict
    def forward(self,x):
        if not self.strict:return super().forward(x)
        B,L=x.shape
        same=torch.where(x==3,2,x)
        z,_=self.ctx(self.conv(self.e(same).transpose(1,2)).transpose(1,2).tanh())
        a=z[x==2];b=z[x==3]
        pair=torch.cat([a,b],1);rev=torch.cat([b,a],1)
        inv=torch.cat([a+b,(a-b).abs()],1)
        tok=torch.cat([z,inv[:,None,:].expand(-1,L,-1)],-1)
        e=self.att(tok).squeeze(-1).masked_fill(x==0,-1e5)
        g=(z*e.softmax(1)[:,:,None]).sum(1)
        p=self.out(torch.cat([pair,g],1));q=self.out(torch.cat([rev,g],1))
        pred=(p+q[:,[1,0,2]])*.5
        return pred,e

def evals(m,rows,v):
    m.eval();pp=[];bad=0;pred_disagree=0
    with torch.inference_mode():
        for i in range(0,len(rows),64):
            X,Y,P=batch(rows,range(i,min(i+64,len(rows))),v);z,_=m(X);alt,_=m(swap(X))
            target=z[:,[1,0,2]]
            bad+=int(((alt-target).abs().amax(1)>1e-5).sum())
            pred_disagree+=int((alt.argmax(1)!=target.argmax(1)).sum())
            temp=z.argmax(1)
            # Separate exactly tied orientation predictions; mark unresolved instead of asserting an edge.
            ties=(z[:,0]==z[:,1])&(z[:,0]>z[:,2])
            pp.extend(torch.where(ties,-1,temp).tolist())
    return metrics(rows,pp)|dict(swap_logit_inconsistencies=bad,swap_label_inconsistencies=pred_disagree,unresolved=pp.count(-1))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);R=Random(a.seed+88)
    tr=synthetic(TRAIN,9791,1600);val=synthetic(NEW,6299,240)
    ar=archive(a.root/'data.jsonl',a.root/'rcpsp-sm-structs.json',a.manifest)
    v={'<a>':2,'<b>':3,'<c>':4}
    for w in sorted({i for words,y,p,k in tr for i in words}):
        if w not in v:v[w]=len(v)+2
    b=Edge(len(v)+2);d=Edge(len(v)+2,True);d.load_state_dict(b.state_dict())
    mods={'ordinary':b,'strict_swap':d}
    opt={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in mods.items()}
    for i in range(950):
        X,Y,P=batch(tr,R.sample(range(len(tr)),48),v)
        for k,m in mods.items():
            o=opt[k];o.zero_grad(set_to_none=True)
            Z,A=m(X);loss=F.cross_entropy(Z,Y);loss.backward();o.step()
    score={j:{k:evals(m,x,v) for k,m in mods.items()} for j,x in [('new_own_templates',val),('previously_inspected_confirmation_summary',ar)]}
    assert all(q['strict_swap']['swap_logit_inconsistencies']==0 for q in score.values())
    atomic(a.out,dict(route='strict_exchange_equivariant_direction',seed=a.seed,steps=950,results=score,
      notes='Swapping candidate tags exactly swaps signed classes while leaving sibling class unchanged; mathematical invariance is not correctness. Fresh authored templates plus the already V535-inspected benchmark panel, so benchmark comparisons are exploratory. Training is only on own clauses.'))
if __name__=='__main__':main()
