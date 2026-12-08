"""Learn and exhaustively inspect local transition networks; audit autonomous GCD offline."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
import random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from discrete_gcd_runtime import HL,HR,SH_BOTH,SH_LEFT,SH_RIGHT,SUB_LEFT,SUB_RIGHT,Tables,execute
from learned_arithmetic_chain import save

STEPS=600
DIMS=((3,2,2),(2,2),(3,2,2,2,2),(2,2,2))
CLASSES=(3,2,7,4)


def dispatcher(g,l,r,a,b):
    if not l:return HR
    if not r or g==1:return HL
    if not a and not b:return SH_BOTH
    if not a:return SH_LEFT
    if not b:return SH_RIGHT
    return SUB_LEFT if g==2 else SUB_RIGHT


def reference(rows):
    i,z=rows
    if i==0:
        g,a,b=z
        return g if g!=1 else 1+a-b
    if i==1:return int(any(z))
    if i==2:return dispatcher(*z)
    a,b,borrow=z;v=a-b-borrow
    return (v%2)+2*int(v<0)


def inputs():
    for dims in DIMS:
        rows=list(product(*(range(d) for d in dims)))
        it=torch.tensor(rows)
        enc=torch.cat([F.one_hot(it[:,j],d) for j,d in enumerate(dims)],dim=1).float()
        yield enc,rows


def corpus():
    return [(x,torch.tensor([reference((key,z)) for z in rows]))
            for key,(x,rows) in enumerate(inputs())]


class Cells(nn.Module):
    def __init__(self):
        super().__init__()
        self.cores=nn.ModuleList(nn.Sequential(nn.Linear(sum(d),24),nn.GELU(),nn.Linear(24,k))
                                 for d,k in zip(DIMS,CLASSES))

    @torch.inference_mode()
    def compiled(self):
        parts=[core(x).argmax(1).numpy().astype(np.uint8).reshape(dims)
               for core,dims,(x,_) in zip(self.cores,DIMS,inputs())]
        return Tables(*parts)

    @torch.inference_mode()
    def audit_local(self):
        metrics=[]
        for core,(x,y) in zip(self.cores,corpus()):
            z=core(x)
            z1=torch.cat([core(row[None]) for row in x])
            pred=z.argmax(1); singleton=z1.argmax(1)
            other=z.clone();other.scatter_(1,y[:,None],float("-inf"))
            metrics.append(dict(n=len(x),correct=int(pred.eq(y).sum()),singleton_correct=int(singleton.eq(y).sum()),
                                min_margin=float((z.gather(1,y[:,None]).flatten()-other.amax(1)).amin()),
                                batch_singleton_agreement=int(pred.eq(singleton).sum())))
        return metrics


def authentic_pairs(width):
    rng=random.Random(912700+width)
    n=1<<width
    if width==6:return [(a,b) for a in range(n) for b in range(n)],{
        "exhaustive":n*n}
    out=[(rng.randrange(n),rng.randrange(n)) for _ in range(256)]
    out.extend([(0,0),(0,n-1),(n-1,0),(n-1,n-1)])
    for j in range(64):
        g=(1,3,5)[j%3]
        h=j%max(1,min(5,width-4))
        odd=rng.randrange(1,max(2,n//((g<<h)*2)))|1
        m=min(2**(1+j%max(1,min(8,width-3))),max(2,(n-1)//(g<<h)-odd-1))
        m-=m%2
        a,b=odd*(g<<h),(odd+m)*(g<<h)
        if not 0<=a<b<n:continue
        # Include both orders and the nearby exact-equality case; expected endpoint is evaluated offline.
        out.extend(((a,b),(b,a),(a,a)))
    return out,{"sampled":len(out),"ordinary":256,"edges":4,"near_or_equal":len(out)-260}


def encode(pairs,width):
    scalar=lambda i:[int(b) for b in format(i,f"0{width}b")]
    return (np.asarray([scalar(t[0]) for t in pairs],dtype=np.uint8),np.asarray([scalar(t[1]) for t in pairs],dtype=np.uint8))


def decode(bits):
    return [int("".join(map(str,row)),2) for row in bits]


def references(a,b):
    g=1+(a>b)-(a<b)
    return dispatcher(g,int(bool(a)),int(bool(b)),a&1,b&1)


def update_oracle(a,b,z):
    if z==SH_BOTH:return a>>1,b>>1,1
    if z==SH_LEFT:return a>>1,b,0
    if z==SH_RIGHT:return a,b>>1,0
    if z==SUB_LEFT:return a-b,b,0
    if z==SUB_RIGHT:return a,b-a,0
    return a,b,0


def audit(tables,width):
    pairs,cohort=authentic_pairs(width);left,right=encode(pairs,width)
    refs=[gcd(a,b) for a,b in pairs]
    t=perf_counter(); ans,state,trace=execute(left,right,tables,trace=True);elapsed=perf_counter()-t
    value=decode(ans)
    good=[int(k)==1 and x==y for k,x,y in zip(state,value,refs)]
    expect=[(a,b,0) for a,b in pairs]; exact=[True]*len(pairs)
    counts={k:0 for k in ("states","wrong_operands","wrong_actions","false_stops","invariant_errors","non_descents")}
    for ids,u,v,sh,acts in trace:
        for i,a,b,h,z in zip(ids,decode(u),decode(v),sh,acts):
            h,z=int(h),int(z); i=int(i); counts["states"]+=1
            on=(a,b,h)==expect[i]
            ref=references(a,b); choose=z==ref
            inv=(gcd(a,b)<<h)==refs[i]
            if not on:counts["wrong_operands"]+=1
            if not choose:counts["wrong_actions"]+=1
            if z in (HL,HR) and ref not in (HL,HR):counts["false_stops"]+=1
            if not inv:counts["invariant_errors"]+=1
            na,nb,inc=update_oracle(a,b,ref)
            desc=ref in (HL,HR) or (0<=na and 0<=nb and na+nb<a+b)
            if not desc:counts["non_descents"]+=1
            exact[i]&=on and choose and inv and desc
            expect[i]=(na,nb,h+inc)
    return dict(width=width,counts=counts,cohort=cohort,n=len(pairs),endpoints=sum(good),
                exact_trace_and_endpoint=sum(x and y for x,y in zip(good,exact)),
                invalid_borrow=int((state==-1).sum()),step_cap=int((state==-2).sum()),
                inference_wall_s=elapsed,inputs_sha256=sha256(left.tobytes()+right.tobytes()).hexdigest(),
                reference_sha256=sha256(json.dumps(refs,separators=(",",":")).encode()).hexdigest())


def run(cfg):
    torch.set_num_threads(cfg.threads);torch.set_num_interop_threads(1);torch.manual_seed(cfg.seed)
    m=Cells()
    opt=torch.optim.AdamW(m.parameters(),lr=.015)
    contract=dict(version=1,seed=cfg.seed,steps=STEPS,params=sum(x.numel() for x in m.parameters()),
                  init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    cfg.out.mkdir(parents=True,exist_ok=True);cp=cfg.out/"resume.pt";start=0;history=[]
    if cfg.resume:
        seen=torch.load(cp,weights_only=True,map_location="cpu")
        if seen["contract"]!=contract or not 1<=seen["step"]<=STEPS:raise ValueError("wrong training state")
        m.load_state_dict(seen["model"]);opt.load_state_dict(seen["optimizer"]);start=seen["step"];history=seen["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,c=perf_counter(),process_time()
    labels=corpus()
    for i in range(start+1,STEPS+1):
        loss=sum(F.cross_entropy(net(x),y) for net,(x,y) in zip(m.cores,labels))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%100==0:
            history.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,model=m.state_dict(),optimizer=opt.state_dict(),contract=contract,history=history))
    fit_wall=perf_counter()-t;fit_cpu=process_time()-c
    tables=m.eval().compiled();local=m.audit_local()
    res={str(w):audit(tables,w) for w in (6,12,24,40,64)}
    archive=cfg.out/"weights.npz";tmp=archive.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(archive)
    d=dict(config=contract,fit_wall_seconds=fit_wall,fit_cpu_seconds=fit_cpu,wall_seconds=perf_counter()-t,
           cpu_seconds=process_time()-c,local=local,results=res,weights_sha256=sha256(archive.read_bytes()).hexdigest(),
           history=history)
    tmp=cfg.out/"result.tmp";tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n");tmp.replace(cfg.out/"result.json")
    print(json.dumps(d,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:
        d={}
        for w in (6,12,24,40,64):
            vals,cohort=authentic_pairs(w);l,r=encode(vals,w)
            d[str(w)]=dict(cohort=cohort,n=len(vals),inputs_sha256=sha256(l.tobytes()+r.tobytes()).hexdigest(),
                           reference_sha256=sha256(json.dumps([gcd(*v) for v in vals],separators=(",",":")).encode()).hexdigest())
        print(json.dumps(d,indent=2))
    elif None in (a.seed,a.out):p.error("seed and out required")
    else:run(a)
