"""Train commutative scoring, instead of adding symmetry after optimization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_fraction_candidate_ranker import PROGRAMS,NO,V,Rank,row,batch,train_ids,supervision,seal

STEPS=850
A=tuple(i for i,p in enumerate(PROGRAMS) if p[0]=="ADD")


class EquivariantRank(Rank):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode

    def pair_scores(self,l,r,q):
        ctx=q[:,None,:].expand(-1,len(PROGRAMS),-1)
        op=self.op(self.ops)[None].expand(len(l),-1,-1)
        x=self.score(torch.cat((l,r,ctx,op),-1)).squeeze(-1)
        y=self.score(torch.cat((r[:,A],l[:,A],ctx[:,A],op[:,A]),-1)).squeeze(-1)
        avg=(x[:,A]+y)*.5
        if self.mode=="symmetric":
            return torch.cat((avg,x[:,len(A):]),-1)
        return x+avg.sum(dim=1,keepdim=True)*0.

    def forward(self,x,p,n):
        states,_=self.reader(self.emb(x))
        i=torch.arange(len(x))
        q=states[i,n-1]
        slots=states[i[:,None],p]
        return torch.cat((self.pair_scores(slots[:,self.left],slots[:,self.right],q),self.refuse(q)),-1)


def panels():
    out={}
    new_add=PROGRAMS.index(("ADD",0,2))
    new_sub=PROGRAMS.index(("SUB",2,0))
    old_ops=train_ids()
    for seed in (389321,389323):
        rng=np.random.default_rng(seed)
        out[f"{seed}:new_add"]=[row(rng,new_add,j%2,(j//2)%2) for j in range(384)]
        out[f"{seed}:old"]=[row(rng,old_ops[j%len(old_ops)],j%2,(j//2)%2) for j in range(384)]
        out[f"{seed}:new_sub"]=[row(rng,new_sub,j%2,(j//2)%2) for j in range(192)]
        out[f"{seed}:reject"]=[row(rng,NO,j%2,(j//2)%2) for j in range(192)]
        out[f"{seed}:new_wording"]=[row(rng,[new_add,new_sub,NO][j%3],2,(j//2)%2) for j in range(384)]
    return out


@torch.inference_mode()
def measure(net,d):
    x,p,n,y=batch(d);pred=net(x,p,n).argmax(1)
    return dict(n=len(d),joint=int(pred.eq(y).sum()),seal=seal(d),
                false_accepts=int((pred.ne(NO)&y.eq(NO)).sum()),false_refusals=int((pred.eq(NO)&y.ne(NO)).sum()))


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    net=EquivariantRank(c.arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(z.numel() for z in net.parameters()),
         vocabulary_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
         init_sha256=sha256(b"".join(v.detach().numpy().tobytes() for v in net.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";start=0;hist=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("wrong checkpoint")
        net.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);start=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,ptime=perf_counter(),process_time()
    ids=train_ids()
    for k in range(start+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([389300,c.seed,k]))
        raw=[];mask=[]
        for i in range(48):
            j=ids[(k+i)%len(ids)]
            raw.append(row(rng,j,int(rng.integers(2)),int(rng.integers(2))))
            mask.append(supervision(j,rng,"intersection"))
        x,p,n,y=batch(raw);allowed=torch.tensor(mask);v=net(x,p,n)
        if not allowed[torch.arange(len(y)),y].all():raise ValueError("reference conflict")
        loss=(torch.logsumexp(v,dim=1)-torch.logsumexp(v.masked_fill(~allowed,-1e5),dim=1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if k%85==0:
            hist.append(dict(step=k,loss=float(loss.detach()),mean_allowed=float(allowed.sum(1).float().mean())))
            save(cp,dict(step=k,model=net.state_dict(),optimizer=opt.state_dict(),history=hist,contract=cfg))
    rs={k:measure(net.eval(),d) for k,d in panels().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in net.state_dict().items()})
    tmp.replace(w)
    record=dict(config=cfg,results=rs,history=hist,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-ptime)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("ordered","symmetric"));p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:seal(v) for k,v in panels().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm, out required")
    else:run(a)
