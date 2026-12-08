"""Learn the six-way local decision table for binary division and audit the composition."""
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

from discrete_fraction_runtime import divide,reduce
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_discrete_gcd import Cells,encode,decode

STEPS=350


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,3))

    @staticmethod
    def inputs():
        return torch.tensor([([int(j==r) for j in range(3)]+[int(j==s) for j in range(2)])
                              for r,s in product(range(3),range(2))],dtype=torch.float32)

    @torch.inference_mode()
    def compiled(self):
        return self.net(self.inputs()).argmax(-1).numpy().astype(np.uint8).reshape(3,2)


def samples(width):
    top=1<<width
    if width==6:return list(product(range(top),range(top)))
    rng=Random(999181+width)
    pairs=[(0,0),(0,top-1),(top-1,0),(top-1,top-1),(1,top-1),(top-1,1)]
    pairs.extend((rng.randrange(top),rng.randrange(top)) for _ in range(220))
    for i in range(80):
        f=rng.randrange(2, max(3,top//625))
        x,y=rng.randrange(1,300),rng.randrange(1,300)
        if max(f*x,f*y)<top:pairs.extend(((f*x,f*y),(f*y,f*x)))
    return pairs


def seal(w,pairs):
    l,r=encode(pairs,w)
    truth=[None if not d else (z.numerator,z.denominator) for n,d in pairs for z in [Fraction(n,d) if d else None]]
    return dict(n=len(pairs),input_sha256=sha256(l.tobytes()+r.tobytes()).hexdigest(),
                fraction_sha256=sha256(json.dumps(truth,separators=(",",":")).encode()).hexdigest())


def offline_partition(y):
    return [int("".join(map(str,row)),2) for row in y]


def audit(gate,tables,w):
    p=samples(w);n,d=encode(p,w)
    t=perf_counter()
    ln,ld,status,three=reduce(n,d,tables,gate,trace=True)
    q,r,s,div_trace=divide(n,d,tables,gate,trace=True)
    elapsed=perf_counter()-t
    ln,ld,q,r=map(decode,(ln,ld,q,r))
    fr=0; dv=0; ok_trace=[True]*len(p); any_valid=0; any_zero=0
    for i,(a,b) in enumerate(p):
        if b:
            target=Fraction(a,b); any_valid+=1
            fr+=int(status[i]==1 and (ln[i],ld[i])==(target.numerator,target.denominator))
            dv+=int(s[i]==1 and (q[i],r[i])==divmod(a,b))
        else:
            any_zero+=1
            fr+=int(status[i]==-1)
            dv+=int(s[i]==-1)
    direct_errors=0;checked=0
    prior=[0]*len(p)
    for j,(work,order,actions) in enumerate(div_trace):
        for i,(a,b) in enumerate(p):
            bit=(a>>(w-j-1))&1
            rr=(prior[i]<<1)|bit
            ref=2 if b==0 else int(rr>=b)
            cmp=1+(rr>b)-(rr<b)
            correct=(int(actions[i])==ref and int(order[i])==cmp)
            if b:
                correct&=(offline_partition(work[i:i+1])[0]==rr)
            checked+=1;direct_errors+=int(not correct);ok_trace[i]&=correct
            if ref==1:rr-=b
            prior[i]=rr
    claim=dict(composition_audit="fraction endpoints and direct division full traces, compare/subtract cells individually proven by prior GCD audit")
    return dict(**seal(w,p),division=dv,reduced_fraction=fr,valid=any_valid,invalid_zero=any_zero,
                division_trace_all=sum(ok_trace),division_steps=checked,division_trace_errors=direct_errors,
                invalid_internal=int((status==-2).sum()),cpu_wall_with_trace_seconds=elapsed,**claim)


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    model=Gate(); opt=torch.optim.AdamW(model.parameters(),lr=.02)
    base=Cells().eval(); d,m=public_model(c.cells); base.load_state_dict(d)
    if m["seed"]!=c.seed:raise ValueError("mismatched source seed")
    tables=base.compiled()
    contract=dict(version=1,seed=c.seed,steps=STEPS,parameters=sum(z.numel() for z in model.parameters()),
        gcd_weights_sha256=sha256(c.cells.read_bytes()).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        r=torch.load(cp,weights_only=True,map_location="cpu")
        if r["contract"]!=contract or not 1<=r["step"]<=STEPS:raise ValueError("invalid continuation")
        model.load_state_dict(r["model"]);opt.load_state_dict(r["optimizer"]);old=r["step"];history=r["history"]
    elif cp.exists():raise FileExistsError(cp)
    x=model.inputs(); y=torch.tensor([2,0,2,1,2,1])
    wall,cpu=perf_counter(),process_time()
    for i in range(old+1,STEPS+1):
        loss=F.cross_entropy(model.net(x),y)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%70==0:
            history.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,history=history,contract=contract,model=model.state_dict(),optimizer=opt.state_dict()))
    fit=perf_counter()-wall
    g=model.eval().compiled()
    result={str(w):audit(g,tables,w) for w in (6,16,32,64)}
    out=c.out/"weights.npz";tmp=out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    tmp.replace(out)
    response=dict(config=contract,correct_local=int(np.count_nonzero(g.ravel()==y.numpy())),n_local=len(y),results=result,
        fit_wall_seconds=fit,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
        weights_sha256=sha256(out.read_bytes()).hexdigest())
    dst=c.out/"result.tmp";dst.write_text(json.dumps(response,indent=2,allow_nan=False)+"\n");dst.replace(c.out/"result.json")
    print(json.dumps(response,indent=2,allow_nan=False))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seed",type=int,choices=(37,83));a.add_argument("--out",type=Path)
    a.add_argument("--cells",type=Path);a.add_argument("--threads",type=int,default=2)
    a.add_argument("--resume",action="store_true");a.add_argument("--print-seals",action="store_true")
    c=a.parse_args()
    if c.print_seals:print(json.dumps({str(w):seal(w,samples(w)) for w in (6,16,32,64)},indent=2))
    elif None in (c.seed,c.out,c.cells):a.error("seed, out and cells are required")
    else:run(c)
