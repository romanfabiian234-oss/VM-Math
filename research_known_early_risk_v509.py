"""Use a proof of an inactive suffix and learn only its unresolved prefix margin."""
import argparse,copy
from fractions import Fraction
from pathlib import Path
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_latent_frontier_continuation_v501 import make,tensors,labelled
from research_typed_suffix_decoder_v502 import Encoder,physical
from research_finite_pool_selectors_v507 import fresh
from research_regime_risk_v508 import best

def early(x):
    xy=x[:,:2]; p=(xy[:,:,0]*8).round();r=(xy[:,:,1]*16).round();due=(xy[:,:,2]*24).round()
    d3=(x[:,2,2]*24).round(); r3=(x[:,2,1]*16).round();p3=(x[:,2,0]*8).round()
    ub=r.amax(1)+p.sum(1)
    e=torch.maximum(ub,r3)+p3<=d3
    tie=e&((due>=ub[:,None]).all(1))
    return e,tie

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.enc=Encoder();self.diff=nn.Sequential(nn.Linear(8,48),nn.GELU(),nn.Linear(48,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x):
        u,v=self.enc(x)
        l,r=x[:,0],x[:,1]
        m=(self.diff(torch.cat([l,r],1))-self.diff(torch.cat([r,l],1))).squeeze(-1)
        return u,v,m

def custom(seed,n,used):
    # Training supplement sampled from an explicitly late-due suffix population.
    rs=Random(seed);out=[]
    while len(out)<n:
        a,b=[(rs.randint(1,8),rs.randint(0,15),rs.randint(0,30),rs.randint(1,7)) for j in range(2)]
        ub=max(a[1],b[1])+a[0]+b[0]
        d,r,w=rs.randint(1,9),rs.randint(0,18),rs.randint(1,7)
        c=(d,r,max(ub,r)+d+rs.randint(0,10),w);j=(a,b,c);key=tuple(sorted(j[:2])),j[2]
        if key in used:continue
        used.add(key);y,q,z,rev=labelled(j)
        out.append(([[v/s for v,s in zip(x,(8,16,24,8))] for x in j],y,[q[0]/24,q[1]/160],[z[0]/24,z[1]/160],rev))
    return tensors(out)

def assess(rows,models):
    x,y,a,b,r=rows; e,tie=early(x);assert not (tie&(y!=1)).any()
    idx=list(range(len(x)));Random(5233).shuffle(idx)
    cal=torch.zeros(len(x),dtype=torch.bool);cal[idx[:len(x)//3]]=True
    elig=e&~tie;out={}
    for key,net in models.items():
        with torch.inference_mode():
            u,v,h=net(x)
        m=physical(u,x[:,2])-physical(v,x[:,2]);margin=h*160 if key=='early_aux' else m
        bad=torch.where(margin<0,0,2)!=y
        # Two frozen selectors across 12 percentile thresholds, within pooled finite set.
        z,bnd,t=best(elig,margin.abs(),cal,bad,20*24)
        z=z&~cal
        out[key]=dict(eligible_test=int((elig&~cal).sum()),selected=int(z.sum()),wrong=int((z&bad).sum()),
          upper=None if bnd is None else float(bnd),threshold=t,raw_direction_correct=int((elig&~cal&~bad).sum()),
          margin_mae=float((margin[elig&~cal]-(physical(a,x[:,2])-physical(b,x[:,2]))[elig&~cal]).abs().mean()))
    return dict(proven_early_test=int((e&~cal).sum()),proved_tie_test=int((tie&~cal).sum()),opt=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+13)
    seen=set()
    for seed,mode,k,rev in ((111,'in',2400,False),(192,'in',900,False),(293,'goals',900,False),(394,'wide',900,False),(495,'in',420,True),
        (813,'in',2300,False),(922,'in',500,False),(1031,'in',700,False),(1148,'in',1050,False),(1251,'wide',700,False),(1362,'wide',1050,False),
        (2071,'in',2450,False)):make(seed,mode,k,seen,rev)
    for k,seed in [('in',3165),('wide',4293)]:fresh(seed,k,5400,seen)
    P=tensors(make(6337,'in',2100,seen));Q=custom(7449,4400,seen)
    X,Y,A,B,R=[torch.cat(v,0) for v in zip(P,Q)]
    panels={'natural_fixture_mix':fresh(9559,'in',8400,seen),'forced_early_fixture':custom(10669,9000,seen)}
    base=Model();mods={'ordinary_state':base,'early_aux':copy.deepcopy(base)}
    ops={k:torch.optim.AdamW(v.parameters(),lr=.002) for k,v in mods.items()}
    for j in range(2200):
        i=torch.randint(0,len(X),(64,),generator=g);xx=X[i];aa=A[i];bb=B[i];e,tie=early(xx)
        for k,mod in mods.items():
            opt=ops[k];opt.zero_grad(set_to_none=True)
            u,v,h=mod(xx);loss=F.mse_loss(u,aa)+F.mse_loss(v,bb)
            if k=='early_aux' and e.any():loss+=.7*F.smooth_l1_loss(h[e],(aa[e,1]-bb[e,1]))
            loss.backward();opt.step()
    for m in mods.values():m.eval()
    out={k:assess(v,mods) for k,v in panels.items()}
    atomic(a.out,dict(route='proven_early_suffix_selective_risk',seed=a.seed,train=len(X),steps=2200,results=out,
      notes='Fresh independently generated math fixtures. Two exact sufficient gates use known times, not labels: upper bound on both prefix completion orders, and sufficient proof of zero penalty. Frozen per-pool risk bounds apply only to held remaining samples. Forced-early pool is not a real deployment mix.'))
if __name__=='__main__':main()
