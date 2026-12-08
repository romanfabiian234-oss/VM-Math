"""Independent learned residue check for a proposed integer arithmetic result."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter,process_time

import torch

from batched_neural_math import step_all
from train_numeric_register_feedback import load_arithmetic
from vm_math_affine_neural_demo import model_for


@torch.inference_mode()
def check(net,rows):
    outcomes=["unknown"]*len(rows)
    position=[];typed=[];want=[]
    for i,(o,x,y,r) in enumerate(rows):
        if type(o) is not int or o not in (0,1,2,3) or any(type(v) is not int or not 0<=v<10**8 for v in (x,y,r)):
            continue
        if o==3 and y%31==0:
            continue  # no inference for zero denominator in the residue field
        position.append(i);typed.append((x%31,o,y%31));want.append(r%31)
    for j in range(0,len(typed),128):
        a,o,b=torch.tensor(typed[j:j+128]).T.contiguous()
        v=net(a,o[:,None],b[:,None],"hard-indexed").argmax(-1).flatten().tolist()
        for k,c,target in zip(position[j:j+128],v,want[j:j+128],strict=True):
            outcomes[k]="agree" if c==target else "disagree"
    return outcomes


def benchmark():
    r=random.Random(284114)
    out=[]
    for o,n in ((0,320),(1,320),(2,320),(3,320)):
        for i in range(n):
            if o==0:
                x,y=(r.randrange(0,45_000_000) for _ in (0,1));z=x+y
            elif o==1:
                y,x=sorted(r.randrange(0,90_000_000) for _ in (0,1));z=x-y
            elif o==2:
                x,y=(r.randrange(0,9000) for _ in (0,1));z=x*y
            else:
                y=1+r.randrange(100);z=r.randrange(0,500000)
                x=y*z if i%5 else y*z+(1 if y!=1 else 0)
                if x%y:z=None
            out.append((o,x,y,z))
    return out


def mutations(rows):
    one=[];collision=[]
    for o,a,b,z in rows:
        if z is None:continue
        d=1 if z%10!=9 else -1
        q=z+d
        alt=z+31 if z+31<10**8 else z-31
        one.append((o,a,b,q))
        collision.append((o,a,b,alt))
    return one,collision


def grouped(rows,decisions):
    result=Counter()
    for (o,*_),d in zip(rows,decisions,strict=True):
        result[d]+=1;result[f"op{o}_{d}"]+=1
    return result


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    network,head=load_arithmetic(a.arithmetic,a.division)
    guard,sha=model_for(a.seed)
    rows=benchmark()
    basis=[(o,Fraction(x),Fraction(y)) for o,x,y,_ in rows]
    calc=step_all(network,head,basis)
    batch=[(o,x,y,int(z) if z is not None else None) for (o,x,y,_),z in zip(rows,calc,strict=True)]
    observed=check(guard,batch)
    quality=Counter()
    for (o,x,y,target),(_,_,_,z),checked in zip(rows,batch,observed,strict=True):
        quality["cases"]+=1
        if z is None:
            quality["no_claim_made"]+=1
            quality["defined_no_claim"]+=target is not None
        else:
            prefix="real_correct" if z==target else "real_wrong"
            quality[prefix]+=1;quality[f"{prefix}_{checked}"]+=1
    m0,m31=mutations(rows)
    checks={k:grouped(r,check(guard,r)) for k,r in
            (("true",rows),("one_digit_shift",m0),("mod31_collision",m31))}
    times={"main":[],"guard":[]}
    for i in range(5):
        for method in (("main","guard") if i%2==0 else ("guard","main")):
            t=perf_counter()
            if method=="main":step_all(network,head,basis)
            else:check(guard,batch)
            if i:times[method].append(perf_counter()-t)
    return dict(seed=a.seed,archive_sha256=sha,real_predictions=quality,controlled_mutations=checks,
                inputs_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
                overhead_seconds={k:median(v) for k,v in times.items()},trials=times,
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
