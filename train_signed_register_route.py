"""Learn signed addition/subtraction control, verifying chained registers offline."""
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
from learned_arithmetic_chain import save
from signed_register_runtime import execute_registers
from train_discrete_gcd import decode

STEPS=360


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(3,18),nn.GELU(),nn.Linear(18,2))

    @staticmethod
    def inputs():
        return torch.tensor(list(product(range(2),repeat=3)),dtype=torch.float32)

    @torch.inference_mode()
    def compiled(self):
        return self.core(self.inputs()).argmax(1).numpy().astype(np.uint8).reshape(2,2,2)


def teacher_route(op,a,b):
    return (op+a+b)%2


def signed(n,d=1):
    return (int(n<0),abs(n),d)


def make_sets(w):
    rng=Random(910120+w);base=1<<w;maxn=base-1
    sets={}
    # Exhaust all sign choices for both routes, both orders of magnitudes,
    # zero in either lane, and equal opposite/equal magnitudes.
    edge=[]
    for op,sa,sb,test in product(range(2),range(2),range(2),range(6)):
        a,b=((7,5),(5,7),(6,6),(0,4),(4,0),(0,0))[test]
        edge.append((((sa,a,3),(sb,b,4),signed(0),signed(0)),((op,0,1),(0,4,2),(1,4,3),(0,5,6))))
    sets["signed_grid"]=edge
    special=[
        ((signed(maxn),signed(1),signed(-maxn),signed(-1)),((0,0,1),(0,4,2),(0,5,3),(0,6,3))),
        ((signed(-maxn),signed(-1),signed(maxn),signed(1)),((0,0,1),(0,4,2),(0,5,3),(0,6,3))),
        ((signed(maxn-1,maxn),signed(1,maxn),signed(0),signed(-1)),((0,0,1),(0,4,3),(0,5,2),(1,6,6))),
        ((signed(1,maxn-1),signed(1,maxn),signed(0),signed(1)),((0,0,1),(1,4,4),(0,5,2),(0,6,3))),
        ((signed(5,7),signed(10,14),signed(-5,7),signed(0)),((0,0,2),(1,1,0),(0,5,4),(1,6,1))),
        ((signed(1),signed(2),signed(3),signed(0)),((0,0,1),(0,5,4),(0,5,2),(0,3,3))),
        ((signed(1),signed(2),signed(3),signed(0)),((0,0,1),(0,5,4),(0,-1,2),(0,3,3))),
        ((signed(1),signed(2),signed(3),signed(0)),((0,0,1),(2,4,1),(0,1,2),(0,3,3))),
        ((signed(1),signed(2),signed(3),signed(0,0)),((0,0,1),(0,4,1),(0,1,2),(0,3,3))),
    ]
    sets["boundary_and_early_reject"]=special
    rnd=[]
    for i in range(144):
        limit=min(maxn, 11 if i%2 else 230)
        inp=tuple((rng.randrange(2),rng.randrange(0,limit+1),rng.randrange(1,limit+1)) for _ in range(4))
        program=[]
        for step in range(4):
            if step and rng.random()<.6:l=3+step
            else:l=rng.randrange(4+step)
            r=rng.randrange(4+step)
            program.append((rng.randrange(2),l,r))
        rnd.append((inp,tuple(program)))
    sets["random_reuse"]=rnd
    return sets


def look(w,plans):
    regs=[];results=[]
    for vals,steps in plans:
        r=[];fault=1;first=-1
        for sign,n,d in vals:
            if d==0:
                fault=-1;break
            r.append(Fraction(-n if sign else n,d))
        traces=[]
        if fault==1:
            for j,(op,l,t) in enumerate(steps):
                if op not in (0,1) or not (0<=l<len(r) and 0<=t<len(r)):
                    fault=-2;first=j;break
                out=r[l]-r[t] if op else r[l]+r[t]
                if max(abs(out.numerator).bit_length(),out.denominator.bit_length())>w:
                    fault=-3;first=j;break
                traces.append((j,out));r.append(out)
        regs.append(traces);results.append((fault,first,r[-1] if fault==1 else None))
    return regs,results


def bits(v,w):
    return [int(b) for b in f"{v:0{w}b}"]


def arrays(w,plans):
    inp=[z[0] for z in plans]
    s=np.asarray([[o[0] for o in m] for m in inp],dtype=np.uint8)
    u=np.asarray([[bits(o[1],w) for o in m] for m in inp],dtype=np.uint8)
    v=np.asarray([[bits(o[2],w) for o in m] for m in inp],dtype=np.uint8)
    program=np.asarray([z[1] for z in plans],dtype=np.int16)
    return s,u,v,program


def seal(w,plans):
    h=lambda v:sha256(v).hexdigest()
    records,final=look(w,plans)
    return dict(n=len(plans),input_sha256=h(b"".join(z.tobytes() for z in arrays(w,plans))),
                reference_sha256=h(json.dumps((records,final),default=str,separators=(",",":")).encode()))


def verdict(w,plans,backend,table):
    a=arrays(w,plans);refs,expected=look(w,plans)
    wall=perf_counter()
    s,n,d,states,first,tr=execute_registers(*a,backend,table,trace=True)
    elapsed=perf_counter()-wall
    branch_fail=0
    trace=[[] for _ in plans]
    zero_sign=0
    for t,ids,na,da,sign,learned_op in tr:
        for i,x,y,neg,mode in zip(ids,decode(na),decode(da),sign,learned_op):
            if not x and neg:zero_sign+=1
            trace[int(i)].append((t,Fraction(-x if neg else x,y) if y else "invalid_zero_denominator"))
            op,p,q=plans[i][1][t]
            init=plans[i][0]
            def sg(r):
                if r<4:
                    return int(init[r][0] and init[r][1]!=0)
                return int(refs[i][r-4][1]<0)
            if max(p,q)>=4+len(refs[i]):branch_fail+=1
            else:branch_fail+=int(mode!=teacher_route(op,sg(p),sg(q)))
    outcomes=[]
    for i,x,y in zip(range(len(n)),decode(n),decode(d)):
        outcomes.append((int(states[i]),int(first[i]),(Fraction(-x if s[i] else x,y) if y else "invalid_zero_denominator") if states[i]==1 else None))
    final=[u==v for u,v in zip(outcomes,expected)]
    traces=[a==b for a,b in zip(trace,refs)]
    reject=[z[0]!=1 for z in expected]
    return dict(**seal(w,plans),exact=int(sum(a and b for a,b in zip(final,traces))),
                endpoints=sum(final),trace_exact=sum(traces),expected_rejected=sum(reject),
                rejected_reasons={str(e):sum(x[0]==e for x in expected) for e in (-1,-2,-3)},
                false_accepts=sum(bool(x and s==1) for x,s in zip(reject,states)),
                canonical_zero_failures=zero_sign,dispatch_failures=branch_fail,
                observations=sum(map(len,trace)),wall_with_trace_s=elapsed)


def train(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    model=Route();opt=torch.optim.AdamW(model.parameters(),lr=.02)
    backend=load_backend(a.stack,a.seed)
    meta=dict(version=1,seed=a.seed,steps=STEPS,params=sum(v.numel() for v in model.parameters()),
              backend_weights={k:sha256((a.stack/k).read_bytes()).hexdigest() for k in (
                  f"neural-gcd-discrete-v1-{a.seed}-step600.npz",f"neural-division-fraction-v1-{a.seed}-step350.npz",
                  f"neural-rational-algebra-v1-{a.seed}-step360.npz")})
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;hist=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=meta or not 1<=d["step"]<=STEPS:raise ValueError("bad signed resume checkpoint")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    x=model.inputs()
    y=torch.tensor([teacher_route(*v) for v in product(range(2),repeat=3)])
    t,cpu=perf_counter(),process_time()
    for i in range(old+1,STEPS+1):
        loss=F.cross_entropy(model.core(x),y)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%90==0:
            hist.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,model=model.state_dict(),optimizer=opt.state_dict(),contract=meta,history=hist))
    fit_seconds=perf_counter()-t
    tab=model.eval().compiled()
    with torch.inference_mode():solo=torch.cat([model.core(v[None]).argmax(1) for v in x]).tolist()
    results={f"{w}:{k}":verdict(w,p,backend,tab) for w in (6,16,30) for k,p in make_sets(w).items()}
    path=a.out/"weights.npz";tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    tmp.replace(path)
    report=dict(config=meta,results=results,history=hist,weights_sha256=sha256(path.read_bytes()).hexdigest(),
        local_batch=int((tab.ravel()==y.numpy()).sum()),local_single=sum(a==b for a,b in zip(solo,y.tolist())),
        fit_wall_seconds=fit_seconds,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--stack",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({f"{w}:{k}":seal(w,v) for w in (6,16,30) for k,v in make_sets(w).items()},indent=2))
    elif None in (a.seed,a.stack,a.out):p.error("need seed, stack and out")
    else:train(a)
