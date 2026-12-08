"""Synthetic grounded role-binding pilot; never trains on TabFact review tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save


ALPHA=12
N=ALPHA**2
STEPS=950
ANCHORS={k:N+i for i,k in enumerate(("for","is","at","compare","and","under","above","below"))}


def sample(rng,count,rows,cols,zone,templates):
    domain=np.asarray([i for i in range(N) if (i%5==0)==(zone=="new_keys")])
    rr=[];cc=[];tab=[];query=[];label=[];where=[]
    for i in range(count):
        r=rng.choice(domain,rows,replace=False)
        c=rng.choice(domain,cols,replace=False)
        x=rng.normal(0,1,(rows,cols)).astype(np.float32)
        u,v=rng.choice(rows,2,replace=False).tolist();j=int(rng.integers(0,cols));direction=int(rng.integers(0,2))
        k=ANCHORS["above" if direction==0 else "below"]
        y=int(x[u,j]>x[v,j]) if direction==0 else int(x[u,j]<x[v,j])
        forms=((ANCHORS["for"],c[j],r[u],k,r[v],ANCHORS["is"],ANCHORS["at"]),
               (r[u],ANCHORS["is"],k,r[v],ANCHORS["at"],c[j],ANCHORS["for"]),
               (ANCHORS["compare"],r[u],k,r[v],ANCHORS["under"],c[j],ANCHORS["and"]),
               (ANCHORS["under"],c[j],ANCHORS["compare"],r[u],ANCHORS["is"],k,r[v]))
        tag=templates[i%len(templates)]
        rr.append(r);cc.append(c);tab.append(x);query.append(forms[tag]);label.append(y);where.append((u,v,j))
    return tuple(torch.from_numpy(np.asarray(x)) for x in (rr,cc,tab,query,label,where))


class Bind(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Embedding(ALPHA,24)
        self.b=nn.Embedding(ALPHA,24)
        self.symbol=nn.Embedding(len(ANCHORS),48)
        self.read=nn.GRU(48,64,batch_first=True)
        self.src=nn.Linear(64,48);self.dst=nn.Linear(64,48);self.col=nn.Linear(64,48)
        self.answer=nn.Sequential(nn.Linear(66,42),nn.GELU(),nn.Linear(42,1))

    def ids(self,x):
        return torch.cat((self.a(x//ALPHA),self.b(x%ALPHA)),dim=-1)

    def forward(self,r,c,x,q):
        z=torch.where((q<N)[...,None],self.ids(q.clamp_max(N-1)),
                      self.symbol((q-N).clamp(0,len(ANCHORS)-1)))
        h=self.read(z)[1].squeeze(0)
        rr=self.ids(r);cc=self.ids(c)
        l=(rr*self.src(h)[:,None]).sum(-1)/48**.5
        d=(rr*self.dst(h)[:,None]).sum(-1)/48**.5
        a=(cc*self.col(h)[:,None]).sum(-1)/48**.5
        col=(x*a.softmax(1)[:,None,:]).sum(-1)
        ls=(col*l.softmax(1)).sum(-1)
        ds=(col*d.softmax(1)).sum(-1)
        score=self.answer(torch.cat((h,ls[:,None],ds[:,None]),1)).flatten()
        return score,(l,d,a)


@torch.inference_mode()
def measure(model,d):
    r,c,x,q,y,p=d
    keys=(torch.arange(len(p)),p[:,0],p[:,2]);other=(keys[0],p[:,1],p[:,2])
    moved=x.clone()
    moved[keys],moved[other]=x[other],x[keys]
    scores,where=model(r,c,x,q)
    flipped,_=model(r,c,moved,q)
    b=scores.gt(0).eq(y.bool());e=flipped.gt(0).eq(~y.bool())
    roles=[u.argmax(-1).eq(p[:,i]) for i,u in enumerate(where)]
    return dict(rows=len(y),correct=int(b.sum()),opposite_correct=int(e.sum()),both=int((b&e).sum()),
                unchanged_prediction=int(scores.gt(0).eq(flipped.gt(0)).sum()),
                roles=[int(v.sum()) for v in roles],all_roles=int(torch.stack(roles).all(0).sum()),
                single_allowed_pairs_are_balanced=True)


class TokenBind(Bind):
    """Identify command positions with neural scores; route literal names without supervision at inference."""
    def forward(self,r,c,x,q):
        entity=q<N
        z=torch.where(entity[...,None],self.ids(q.clamp_max(N-1)),
                      self.symbol((q-N).clamp(0,len(ANCHORS)-1)))
        states,tail=self.read(z)
        backward,_=self.read(z.flip(1))
        states=(states+backward.flip(1))*.5
        h=tail.squeeze(0)
        def bind(ids,projection):
            score=(projection(states)*z).sum(-1)/(48**.5)
            match=ids[:,:,None].eq(q[:,None,:]) & entity[:,None,:]
            return score[:,None,:].masked_fill(~match,-24).logsumexp(-1)
        l,d,a=bind(r,self.src),bind(r,self.dst),bind(c,self.col)
        col=(x*a.softmax(1)[:,None,:]).sum(-1)
        ls=(col*l.softmax(1)).sum(-1)
        ds=(col*d.softmax(1)).sum(-1)
        score=self.answer(torch.cat((h,ls[:,None],ds[:,None]),1)).flatten()
        return score,(l,d,a)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    t,cpu=perf_counter(),process_time()
    arch=getattr(a,"arch","last")
    model=TokenBind() if arch=="token" else Bind()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    cfg=dict(version=1,seed=a.seed,arm=a.arm,steps=STEPS,
             params=sum(p.numel() for p in model.parameters()),
             init_sha256=sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest())
    if arch!="last":cfg["architecture"]=arch
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("changed experiment")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old,h=d["step"],d["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,h=0,[]
    for i in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([873411,a.seed,i]))
        r,c,x,q,y,p=sample(rng,64,4,3,"known",(0,1,2))
        z,where=model(r,c,x,q)
        truth=F.binary_cross_entropy_with_logits(z,y.float())
        where_loss=sum(F.cross_entropy(v,p[:,j]) for j,v in enumerate(where))/3
        loss=truth+(.30*where_loss if a.arm=="supervised" else 0*where_loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if i%95==0:
            h.append(dict(step=i,truth=float(truth.detach()),roles=float(where_loss.detach())))
            save(cp,dict(step=i,model=model.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=h))
    model.eval()
    conditions={"same":(4,3,"known",(0,1,2)),"unseen_keys":(4,3,"new_keys",(0,1,2)),
                "larger":(8,5,"known",(0,1,2)),"jointly_new":(8,5,"new_keys",(3,))}
    res={}
    for j,(k,args) in enumerate(conditions.items()):
        data=sample(np.random.default_rng(889031+j),640,*args)
        z=measure(model,data)
        z["panel_sha256"]=sha256(b"".join(v.numpy().tobytes() for v in data)).hexdigest()
        res[k]=z
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:t.detach().numpy() for k,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    v=dict(config=cfg,results=res,steps=STEPS,history=h,weights_sha256=sha256(w.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)
    q=a.out/"result.tmp";q.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n");q.replace(a.out/"result.json")
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("supervised","truth"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arch",choices=("last","token"),default="last")
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
