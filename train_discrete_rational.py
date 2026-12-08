"""Train elementary sum/carry and partial-product cells; test rational composition offline."""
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

from discrete_rational_runtime import rational
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells,encode,decode

STEPS=360
SHAPES=((2,2,2),(2,2))


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.cells=nn.ModuleList((nn.Sequential(nn.Linear(3,16),nn.GELU(),nn.Linear(16,4)),
                                  nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,2))))

    @staticmethod
    def inputs():
        return [torch.tensor(list(product(*(range(j) for j in s))),dtype=torch.float32) for s in SHAPES]

    @torch.inference_mode()
    def compile(self):
        return [f(x).argmax(1).numpy().astype(np.uint8).reshape(s) for f,x,s in zip(self.cells,self.inputs(),SHAPES)]


def training_truth():
    return [torch.tensor([sum(z)%2+2*(sum(z)//2) for z in product(range(2),repeat=3)]),
            torch.tensor([a*b for a,b in product(range(2),repeat=2)])]


def panel(width):
    n=1<<width
    if width==2:
        return list(product(range(n),range(n),range(n),range(n),range(2)))
    rng=Random(143090+width)
    values=[]
    for j in range(240):
        a,b,c,d=(rng.randrange(n) for _ in range(4))
        values.append((a,b,c,d,j%2))
    for j in range(180):
        a,b,c,d=(n-rng.randint(1,min(n-1,127)) for _ in range(4))
        values.extend(((a,b,c,d,0),(a,b,c,d,1),(c,d,a,b,1),(a,b,a,b,1)))
    values.extend(((n-1,n-1,n-1,n-1,0),(0,1,1,n-1,1),(1,0,1,1,0),(1,1,1,0,1)))
    return values


def decimal_reference(v):
    a,b,c,d,sub=v
    if not b or not d:return None
    l,r=Fraction(a,b),Fraction(c,d)
    y=l-r if sub else l+r
    return (int(y<0),abs(y.numerator),y.denominator)


def seal(w,rows):
    n1,d1=encode([(a,b) for a,b,*_ in rows],w)
    n2,d2=encode([(c,d) for _,_,c,d,_ in rows],w)
    op=np.asarray([v[-1] for v in rows],dtype=np.uint8)
    h=lambda z:sha256(z).hexdigest()
    ref=[decimal_reference(v) for v in rows]
    ident=dict(n=len(rows),input_sha256=h(b"".join(x.tobytes() for x in (n1,d1,n2,d2,op))),
               reference_sha256=h(json.dumps(ref,separators=(",",":")).encode()))
    return (n1,d1,n2,d2,op),ref,ident


def audit(w,tables,gate,adder,enable):
    rows=panel(w);args,expected,key=seal(w,rows)
    st=perf_counter()
    sign,num,den,status,diag=rational(*args,tables,gate,adder,enable,trace=True)
    sec=perf_counter()-st
    a,b=decode(num),decode(den)
    tally=dict(exact=0,negative=0,zero=0,expected_invalid=0,exact_invalid=0,incorrect_internal=0,
               left_products=0,right_products=0,denom_products=0,unreduced_magnitude=0)
    for i,e in enumerate(expected):
        if e is None:
            tally["expected_invalid"]+=1
            tally["exact_invalid"]+=int(status[i]==-1)
            tally["exact"]+=int(status[i]==-1)
        else:
            tally["negative"]+=e[0];tally["zero"]+=int(e[1]==0)
            tally["exact"]+=int(status[i]==1 and (int(sign[i]),a[i],b[i])==e)
        tally["incorrect_internal"]+=int(status[i]==-2)
    x1,x2,x3,x4=map(decode,(diag["cross_left"],diag["cross_right"],diag["common_den"],diag["unreduced_abs_num"]))
    for i,(a,b,c,d,sub) in enumerate(rows):
        l,r=a*d,c*b
        tally["left_products"]+=int(x1[i]==l)
        tally["right_products"]+=int(x2[i]==r)
        tally["denom_products"]+=int(x3[i]==b*d)
        tally["unreduced_magnitude"]+=int(x4[i]==(abs(l-r) if sub else l+r))
    return dict(**key,**tally,wall_with_trace_s=sec)


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Local();opt=torch.optim.AdamW(m.parameters(),lr=.021)
    proof=Cells().eval();a,ma=public_model(c.cells);proof.load_state_dict(a)
    model=Gate().eval();b,mb=public_model(c.gate);model.load_state_dict(b)
    cell_sha=sha256(c.cells.read_bytes()).hexdigest()
    if ma["seed"]!=c.seed or mb["seed"]!=c.seed or mb["gcd_weights_sha256"]!=cell_sha:
        raise ValueError("not one compatible learned stack")
    gate=model.compiled();tables=proof.compiled()
    contract=dict(version=1,seed=c.seed,steps=STEPS,new_params=sum(x.numel() for x in m.parameters()),
        gcd_weights_sha256=cell_sha,division_gate_sha256=sha256(c.gate.read_bytes()).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        r=torch.load(cp,weights_only=True,map_location="cpu")
        if r["contract"]!=contract or not 1<=r["step"]<=STEPS:raise ValueError("wrong local arithmetic checkpoint")
        m.load_state_dict(r["model"]);opt.load_state_dict(r["optimizer"]);old=r["step"];history=r["history"]
    elif cp.exists():raise FileExistsError(cp)
    wall,cpu=perf_counter(),process_time()
    x,y=m.inputs(),training_truth()
    for step in range(old+1,STEPS+1):
        loss=sum(F.cross_entropy(f(a),b) for f,a,b in zip(m.cells,x,y))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%90==0:
            history.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),history=history,contract=contract,optimizer=opt.state_dict()))
    fit=perf_counter()-wall
    local=[]
    with torch.inference_mode():
        for f,a,b in zip(m.cells,x,y):
            scores=f(a)
            single=torch.cat([f(v[None]) for v in a])
            local.append(dict(n=len(b),batch_correct=int(scores.argmax(-1).eq(b).sum()),
                              singleton_correct=int(single.argmax(-1).eq(b).sum())))
    carry,enable=m.eval().compile()
    results={str(w):audit(w,tables,gate,carry,enable) for w in (2,8,16,30)}
    archive=c.out/"weights.npz";tmp=archive.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(archive)
    out=dict(config=contract,local=local,results=results,fit_wall_seconds=fit,wall_seconds=perf_counter()-wall,
        cpu_seconds=process_time()-cpu,weights_sha256=sha256(archive.read_bytes()).hexdigest(),history=history)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--cells",type=Path);p.add_argument("--gate",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({str(w):seal(w,panel(w))[-1] for w in (2,8,16,30)},indent=2))
    elif None in (a.seed,a.cells,a.gate,a.out):p.error("seed, cells, gate and out required")
    else:run(a)
