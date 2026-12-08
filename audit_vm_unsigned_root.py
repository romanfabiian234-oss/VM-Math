"""Check trained root-bit routing at unseen widths against offline integer evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from learned_unsigned_root import isqrt_bits
from train_value_support_verifier import atom
from vm_root_digit_policy import compile_policy,load_policy,simple_policy


def pack(vals,width):
    return np.array([[int(x) for x in f"{v:0{width}b}"] for v in vals],dtype=np.uint8)


def unpack(arr):
    return [int("".join(str(int(x)) for x in row),2) for row in arr]


def generated(w):
    rng=Random(576861104+w); lo=1<<(w-1);hi=(1<<w)-1
    roots=list(range(isqrt(lo-1)+1,isqrt(hi)+1))
    a=set()
    for _ in range(30):
        n=rng.choice(roots)
        a.update(x for x in (n*n,n*n-1,n*n+1) if lo<=x<=hi)
    a.update(rng.randint(lo,hi) for _ in range(40))
    a.update((lo,lo+1,hi-1,hi))
    return sorted(a)


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,_,*_=load_stack(a.stack,a.seed);tables=b[0]
    m,meta=load_policy(a.weights)
    if meta["seed"]!=a.seed:raise ValueError("different learned checkpoint")
    compiled=compile_policy(m);base=simple_policy()
    raw=a.fixture.read_bytes();panel=json.loads(raw)
    if len(panel)!=len({r["id"] for r in panel}):raise ValueError("duplicate independent case")
    t=process_time();tot=Counter();details=[]
    for w in range(1,31):
        held=[z for z in panel if max(z["radicand"].bit_length(),1)==w]
        new=generated(w) if w>=13 else []
        if not held and not new:continue
        vals=[x["radicand"] for x in held]+new
        in0=pack(vals,w)
        record={}
        for mode in (("control","neural") if w%2==0 else ("neural","control")):
            start=perf_counter()
            z=isqrt_bits(in0,tables,(lambda rel:compiled[rel]) if mode=="neural" else None,trace=False)
            record[mode]=(z,perf_counter()-start)
        sta,st=record["control"];neu,nt=record["neural"]
        pair=all(np.array_equal(sta[k],neu[k]) for k in ("root","remainder","perfect","status","failure_stage"))
        rt,rp=unpack(neu["root"]),unpack(neu["remainder"])
        cert=sum(int(a0==isqrt(v) and b0==v-a0*a0 and 0<=b0<2*a0+1 and f==(b0==0) and s==1)
            for v,a0,b0,f,s in zip(vals,rt,rp,neu["perfect"],neu["status"],strict=True))
        for q,n,r in zip(held,rt,rp,strict=False):
            if (n,r,r==0)!=(q["root"],q["remainder"],q["perfect"]):raise ValueError("independent boundary label differs")
        deny=isqrt_bits(in0[:3],tables,lambda rel:1-base[rel],trace=False)
        bad_block=int(np.count_nonzero(deny["status"]==-1))
        if bad_block!=len(in0[:3]) or np.any(deny["root"]) or np.any(deny["remainder"]) or np.any(deny["perfect"]):
            raise ValueError("incorrect proposed bit leaked accepted state")
        z=dict(width=w,n=len(vals),authored=len(held),generated=len(new),exact=cert,match_bits=int(pair)*len(vals),
               bad_choice_refused=bad_block,wall_control_s=st,wall_neural_s=nt,perfect=int(neu["perfect"].sum()))
        tot.update({k:v for k,v in z.items() if k!="width"});details.append(z)
    evidence=dict(seed=a.seed,policy_sha=sha256(a.weights.read_bytes()).hexdigest(),fixture_sha=sha256(raw).hexdigest(),
                  results=tot,details=details,native=compiled.tolist(),baseline=base.tolist(),cpu_seconds=process_time()-t)
    atom(a.out,evidence);print(json.dumps(tot))
    if tot["exact"]!=tot["n"] or tot["match_bits"]!=tot["n"]:
        raise ValueError("bitwise transfer gate failed; evidence kept")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("weights","fixture","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
