"""Matched synthetic exact scheduling comparisons: auxiliary partial state vs flat outcome."""
import argparse
from collections import Counter
from random import Random
from pathlib import Path
from time import time
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic

def step(t,c,z):
    dur,r,d,w=z
    t=max(t,r)+dur
    return t,c+w*max(0,t-d)

def labelled(js):
    a,b,c=js
    x=step(*step(0,0,a),b);y=step(*step(0,0,b),a)
    p=step(*x,c)[1];q=step(*y,c)[1]
    goal=1 if p==q else 0 if p<q else 2
    # At least one coordinate changes, lower local cost loses at final completion.
    reversal=(x[1]-y[1])*(p-q)<0
    return goal,x,y,reversal

def make(seed,mode,k,used,only_rev=False):
    rng=Random(seed);parts=[[],[],[]]
    for _ in range(800000):
        if len(parts[0])>=k and len(parts[2])>=k and (only_rev or len(parts[1])>=k):break
        def j():
            if mode=='wide':
                return rng.randint(8,14),rng.randint(14,32),rng.randint(22,50),rng.randint(5,12)
            if mode=='goals':
                return rng.randint(1,7),rng.randint(0,13),rng.randint(9,37),rng.randint(1,7)
            return rng.randint(1,7),rng.randint(0,13),rng.randint(0,24),rng.randint(1,6)
        js=(j(),j(),j())
        key=(tuple(sorted(js[:2])),js[2])
        if key in used:continue
        goal,x,y,r=labelled(js)
        if len(parts[goal])>=k or only_rev and not r:continue
        f=[[v/s for v,s in zip(job,(8,16,24,8))] for job in js]
        parts[goal].append((f,goal,[x[0]/24,x[1]/160],[y[0]/24,y[1]/160],r))
        used.add(key)
    if only_rev:
        assert min(len(parts[0]),len(parts[2]))==k and not parts[1]
    else:assert all(len(x)==k for x in parts)
    allr=sum(parts,[]);rng.shuffle(allr)
    return allr

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.P=nn.Sequential(nn.Linear(8,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        self.A=nn.Linear(32,2)
        self.Z=nn.Sequential(nn.Linear(36,40),nn.GELU(),nn.Linear(40,1))
        self.S=nn.Sequential(nn.Linear(32+4,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x):
        a,b,c=x[:,0],x[:,1],x[:,2]
        ab=self.P(torch.cat([a,b],-1));ba=self.P(torch.cat([b,a],-1))
        ga=self.Z(torch.cat([ab,c],-1));gb=self.Z(torch.cat([ba,c],-1))
        tie=self.S(torch.cat([torch.abs(ab-ba),c],-1))
        return torch.cat([ga-gb,tie,gb-ga],-1),self.A(ab),self.A(ba)

def tensors(rows):
    return tuple(torch.tensor(x) for x in zip(*rows))
def score(net,sets):
    out={}
    for key,(x,y,a,b,r) in sets.items():
        with torch.inference_mode():
            p,u,v=net(x); pred=p.argmax(-1);t=pred==y
            er=torch.cat([(u-a).abs(),(v-b).abs()]).mean(0).tolist()
        out[key]=dict(n=len(y),correct=int(t.sum()),reversal_total=int(r.sum()),reversal_correct=int(t[r].sum()),
                      partial_finish_mae=er[0]*24,partial_penalty_mae=er[1]*160)
    return out

def main():
    import json
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--steps',type=int,required=True);ap.add_argument('--threads',type=int,required=True);a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+113)
    U=set()
    X,Y,A,B,R=tensors(make(111,'in',2400,U))
    sets={'held_in':tensors(make(192,'in',900,U)),'new_goals':tensors(make(293,'goals',900,U)),
          'wider_numbers':tensors(make(394,'wide',900,U)),
          'reversal_only':tensors(make(495,'in',420,U,True))}
    baseline=Net();extra=Net();extra.load_state_dict(baseline.state_dict())
    arms={'outcome_only':baseline,'partial_state_auxiliary':extra}
    opts={k:torch.optim.AdamW(v.parameters(),lr=.002) for k,v in arms.items()};start=time()
    for i in range(a.steps):
        b=torch.randint(0,len(X),(64,),generator=g)
        for key,model in arms.items():
            opt=opts[key];opt.zero_grad(set_to_none=True);L,u,v=model(X[b])
            loss=F.cross_entropy(L,Y[b])
            if key=='partial_state_auxiliary': loss=loss+.30*(F.mse_loss(u,A[b])+F.mse_loss(v,B[b]))
            loss.backward();opt.step()
        if i+1 in (400,800,1200,a.steps):print(json.dumps({'step':i+1,'elapsed_s':time()-start}),flush=True)
    for m in arms.values():m.eval()
    res={k:score(m,sets) for k,m in arms.items()}
    atomic(a.out,dict(route='learned_partial_state_composition',seed=a.seed,training=len(X),steps=a.steps,both_arms=res,
       notes='All comparisons are arithmetic controls built independently from forward scheduling recurrence, not natural-language data. Unchanged architectures and minibatches in each pair; auxiliary labels supplied in training only. Exact rules remain stronger proof baseline.'))
if __name__=='__main__':main()
