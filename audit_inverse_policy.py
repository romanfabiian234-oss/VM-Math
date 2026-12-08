"""Blind evaluation of neural inverse routes plus a frozen learned rational ALU."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from four_op_register_runtime import execute
from train_signed_register_route import arrays
from train_value_support_verifier import atom
from vm_inverse_data import cases
from vm_inverse_policy import load_policy, predict_routes


# Six inverse instructions. k is the known operand, y the current target.
# The public typed path and predicted route determine wiring, not answers.
OPS = ((0,False), (1,False), (1,True), (2,False), (3,False), (3,True))


def target_routes(path):
    # Offline reference, not used by learned modes.
    return [(1,1,0,2,4,4,3,5)[op*2+side] for op,side,_ in path]


def seal(rows):
    wire = [(i,f,str(rhs),[(op,side,str(k)) for op,side,k in path],str(answer))
            for i,f,rhs,path,answer in rows]
    return sha256(json.dumps(wire,separators=(',',':')).encode()).hexdigest()


def pack(initial,path,width=24):
    vals = (initial,*(k for _,_,k in path))
    bits = tuple((int(v<0),abs(v.numerator),v.denominator) for v in vals)
    s,n,d,_ = arrays(width,[(bits,())])
    return s,n,d


def runtime(values, ops, backend, ar):
    regs = len(ops)+1
    program = []
    for j,rid in enumerate(ops):
        op,swap = OPS[rid]
        y = 0 if not j else regs+j-1
        k = j+1
        program.append((op,k,y) if swap else (op,y,k))
    return execute(*values,np.array(program,dtype=np.int16)[None],backend,ar,trace=True)


def encoded_value(s,n,d):
    def read(bits):
        value=0
        for z in bits:value=2*value+int(z)
        return value
    return Fraction((-1 if s else 1)*read(n),read(d))


def true_intermediates(initial, path, oracle):
    # Offline verification of the exact mathematical sequence.
    y = initial
    result = []
    for (_,_,k),r in zip(path,oracle,strict=True):
        if r==0:y += k
        elif r==1:y -= k
        elif r==2:y = k-y
        elif r==3:y *= k
        elif r==4:y /= k
        elif r==5:y = k/y
        else:raise ValueError("unknown offline route")
        result.append(y)
    return result


def run(a, rows):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    local,lmeta = load_policy(a.local); context,cmeta = load_policy(a.context)
    expected=((a.seed,"local"),(a.seed,"context"))
    if tuple((m["seed"],m["arm"]) for m in (lmeta,cmeta))!=expected:
        raise ValueError("different or swapped neural checkpoints")
    _,b,ar,*_=load_stack(a.stack,a.seed); started=process_time()
    total=defaultdict(Counter); family=defaultdict(lambda:defaultdict(Counter)); details=[]
    for j,(i,f,rhs,path,answer) in enumerate(rows):
        tokens=[(op,side) for op,side,_ in path]; literal=pack(rhs,path)
        gold=target_routes(path); order=('local','context','exact_control')
        ideal=true_intermediates(rhs,path,gold)
        if ideal[-1]!=answer:raise ValueError("data solution differs from independent reverse check")
        obs={}
        for pol in order[j%3:]+order[:j%3]:
            t=perf_counter()
            r=predict_routes(local if pol=="local" else context,tokens) if pol!="exact_control" else gold
            sign,n,d,status,first,tape=runtime(literal,r,b,ar)
            ms=perf_counter()-t; valid=status[0]==1
            result=encoded_value(sign[0],n[0],d[0]) if valid else None
            steps = [encoded_value(z[4][0],z[2][0],z[3][0]) for z in tape if len(z[1])]
            math_ok = result==answer
            metrics=dict(n=1,route_exact=int(r==gold),route_tokens=sum(u==v for u,v in zip(r,gold,strict=True)),
                         tokens=len(gold),exact=int(math_ok),full_trace=int(steps==ideal),
                         wrong_accepted=int(valid and not math_ok),refusal=int(not valid),
                         wall_seconds=ms)
            for q in (total[pol],family[f][pol]):q.update(metrics)
            obs[pol]=dict(**metrics,prediction=str(result),routes=r,first_failure=int(first[0]))
        if not obs["exact_control"]["full_trace"]:
            raise ValueError(f"frozen arithmetic failed typed control: {i}")
        details.append(dict(id=i,family=f,shape=tokens,route_gold=gold,answer=str(answer),policies=obs))
    result=dict(seed=a.seed,panel=a.panel,n=len(rows),seal=seal(rows),results=total,families=family,details=details,
                weights={p:sha256(path.read_bytes()).hexdigest() for p,path in (("local",a.local),("context",a.context))},
                cpu_seconds=process_time()-started)
    atom(a.out,result)
    print(json.dumps(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("train","dev","held"),default="held")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("local","context","out"):p.add_argument("--"+k,type=Path)
    p.add_argument("--seal",action="store_true")
    a=p.parse_args(); d=cases(a.panel)
    if a.seal:print(json.dumps(dict(panel=a.panel,seal=seal(d),count=len(d),groups=Counter(x[1] for x in d))))
    elif a.local and a.context and a.out:run(a,d)
    else:p.error("checkpoint and output paths required")
