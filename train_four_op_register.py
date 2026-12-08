"""Learn four-operation signed routing and audit a complete register trace."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_dmath_integer_router import load_backend
from four_op_register_runtime import execute
from learned_arithmetic_chain import save
from train_discrete_gcd import decode
from train_signed_register_route import arrays,signed

STEPS=380


class Gate4(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(6,20),nn.GELU(),nn.Linear(20,4))

    @staticmethod
    def inputs():
        return torch.tensor([[int(t==op) for t in range(4)]+[a,b] for op,a,b in product(range(4),range(2),range(2))],dtype=torch.float32)

    @torch.inference_mode()
    def compiled(self):
        return self.core(self.inputs()).argmax(1).numpy().astype(np.uint8).reshape(4,2,2)


def canonical_route(op,a,b):
    return (op+a+b)%2 if op<2 else op


def synth(w):
    top=(1<<w)-1
    patterns=[
        ((signed(-2,3),signed(5,7),signed(0,3),signed(1)),((3,0,1),(2,4,1),(0,5,0),(1,6,6))),
        ((signed(top,top-1),signed(top-1,top),signed(-1),signed(0)),((2,0,1),(0,4,2),(3,5,4),(1,6,3))),
        ((signed(top),signed(1),signed(0),signed(2)),((0,0,1),(2,4,2),(3,5,3),(0,6,2))),
        ((signed(7),signed(2),signed(0),signed(1)),((2,0,1),(3,4,2),(1,3,3),(2,5,2))),
        ((signed(1),signed(2),signed(3),signed(4)),((0,0,1),(3,5,2),(0,4,2),(1,4,4))),
        ((signed(2),signed(2),signed(1),signed(-1,0)),((2,0,1),(3,4,2),(0,4,2),(1,4,4))),
        ((signed(-1),signed(2),signed(0),signed(1)),((1,0,3),(4,2,1),(2,4,4),(0,4,3))),
        ((signed(-1),signed(2),signed(0),signed(1)),((2,0,2),(3,4,3),(2,5,1),(1,6,5))),
    ]
    signed_grid=[]
    for op,a,b in product(range(4),range(2),range(2)):
        signed_grid.append((((a,5,7),(b,2,3),signed(0),signed(1)),((op,0,1),(3,4,3),(2,5,3),(0,6,2))))
        signed_grid.append((((a,0,7),(b,3,4),signed(0),signed(1)),((op,0,1),(0,4,2),(3,5,3),(0,6,2))))
    rng=Random(550411+w);randomized=[]
    for j in range(160):
        cap=min(top,11 if j%2 else 290)
        v=tuple((rng.randrange(2),rng.randrange(cap+1),rng.randrange(1,cap+1)) for _ in range(4))
        p=tuple((rng.randrange(4),3+t if t and rng.random()<.62 else rng.randrange(4+t),rng.randrange(4+t)) for t in range(4))
        randomized.append((v,p))
    return {"boundaries":patterns,"signed_grid":signed_grid,"random":randomized}


def math_ref(w,group):
    writes=[];stop=[]
    for bits,plan in group:
        r=[];hist=[];code=1;first=-1
        for s,n,d in bits:
            if not d:code=-1;break
            r.append(Fraction(-n if s else n,d))
        if code==1:
            for j,(op,u,v) in enumerate(plan):
                if not (0<=op<4 and 0<=u<len(r) and 0<=v<len(r)):
                    code=-2;first=j;break
                a,b=r[u],r[v]
                if op==3 and b==0:code=-5;first=j;break
                out=(a+b if op==0 else a-b if op==1 else a*b if op==2 else a/b)
                if max(abs(out.numerator).bit_length(),out.denominator.bit_length())>w:
                    code=-3;first=j;break
                hist.append((j,out));r.append(out)
        writes.append(hist)
        stop.append((code,first,r[-1] if code==1 else None))
    return writes,stop


def seal(w,group):
    ref=math_ref(w,group)
    return dict(n=len(group),input_sha256=sha256(b"".join(x.tobytes() for x in arrays(w,group))).hexdigest(),
       reference_sha256=sha256(json.dumps(ref,default=str,separators=(",",":")).encode()).hexdigest())


def audit(w,group,backend,routes):
    expected,ev=math_ref(w,group)
    tick=perf_counter()
    sign,n,d,status,first,log=execute(*arrays(w,group),backend,routes,trace=True)
    elapsed=perf_counter()-tick
    tr=[[] for _ in group];fault=zero=0
    for step,idx,a,b,s,chosen in log:
        for i,x,y,z,c in zip(idx,decode(a),decode(b),s,chosen):
            i=int(i);zero+=int(x==0 and z!=0)
            tr[i].append((step,Fraction(-x if z else x,y) if y else "bad_denominator"))
            op,p,q=group[i][1][step]
            prefix=group[i][0]
            def neg(r):
                if r<4:return int(prefix[r][0] and prefix[r][1]!=0)
                return int(expected[i][r-4][1]<0)
            if max(p,q)>=4+len(expected[i]):fault+=1
            else:fault+=int(c!=canonical_route(op,neg(p),neg(q)))
    ans=[(int(c),int(t),(Fraction(-x if s else x,y) if y else "bad_denominator") if c==1 else None)
          for c,t,x,y,s in zip(status,first,decode(n),decode(d),sign)]
    ok=[a==b and a0==b0 for a,b,a0,b0 in zip(ans,ev,tr,expected)]
    return dict(**seal(w,group),full=sum(ok),trace=sum(x==y for x,y in zip(tr,expected)),
        endpoints=sum(x==y for x,y in zip(ans,ev)),canonical_zero_errors=zero,
        dispatch_errors=fault,midpoints=sum(map(len,tr)),rejected={str(t):sum(d[0]==t for d in ev) for t in (-1,-2,-3,-5)},
        false_accept=sum(int(x[0]==1 and y[0]!=1) for x,y in zip(ans,ev)),wall_with_trace_s=elapsed)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    model=Gate4(); opt=torch.optim.AdamW(model.parameters(),lr=.02)
    backend=load_backend(a.stack,a.seed)
    contract=dict(version=1,seed=a.seed,steps=STEPS,params=sum(x.numel() for x in model.parameters()),
                  backend_weights={k:sha256((a.stack/k).read_bytes()).hexdigest() for k in (
                    f"neural-gcd-discrete-v1-{a.seed}-step600.npz",f"neural-division-fraction-v1-{a.seed}-step350.npz",
                    f"neural-rational-algebra-v1-{a.seed}-step360.npz")})
    a.out.mkdir(parents=True,exist_ok=True); cp=a.out/"resume.pt";old=0;hist=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=contract or not 1<=d["step"]<=STEPS:raise ValueError("bad checkpoint")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    x=model.inputs();labels=torch.tensor([canonical_route(*v) for v in product(range(4),range(2),range(2))])
    ts,tc=perf_counter(),process_time()
    for i in range(old+1,STEPS+1):
        loss=F.cross_entropy(model.core(x),labels)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%95==0:
            hist.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,model=model.state_dict(),optimizer=opt.state_dict(),contract=contract,history=hist))
    fit=perf_counter()-ts
    route=model.eval().compiled()
    with torch.inference_mode():single=torch.cat([model.core(t[None]).argmax(1) for t in x])
    out={f"{w}:{name}":audit(w,g,backend,route) for w in (6,16,30) for name,g in synth(w).items()}
    fn=a.out/"weights.npz";tmp=fn.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    tmp.replace(fn)
    v=dict(config=contract,results=out,history=hist,weights_sha256=sha256(fn.read_bytes()).hexdigest(),
           local_batch=int(np.count_nonzero(route.ravel()==labels.numpy())),local_single=int(single.eq(labels).sum()),
           fit_wall_seconds=fit,wall_seconds=perf_counter()-ts,cpu_seconds=process_time()-tc)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(v,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--stack",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({f"{w}:{n}":seal(w,v) for w in (6,16,30) for n,v in synth(w).items()},indent=2))
    elif None in (a.seed,a.out,a.stack):p.error("seed, stack and out required")
    else:run(a)
