"""Measure calculator errors on literal shapes found in ordinary arithmetic."""
import argparse
from collections import Counter
from pathlib import Path
import json
from random import Random
from fractions import Fraction as Q
from time import perf_counter

import torch

from audit_neural_plan_execution import arithmetic,NEURAL_OPERATION
from learned_arithmetic_chain import P,VOCAB


def cases(kind,size=360):
    r=Random(24839114)
    for i in range(size):
        op=i%3
        if kind=="small_leading":
            a,b=r.randrange(100),r.randrange(100)
        elif kind=="zero_stress":
            a,b=r.randrange(20),r.randrange(20)
            if i%4==0:
                a=0
            elif i%4==1:
                b=0
        else:
            a,b=r.randrange(10**6,10**7),r.randrange(10**6,10**7)
        if op==1:
            a,b=max(a,b),min(a,b)
        if op==2:
            b%=10
        expected=(a+b,a-b,a*b)[op]
        yield a,b,op,expected


def bits(a,width):
    return list(map(int,str(a).zfill(width)[::-1]))


@torch.no_grad()
def model(net,kind,width):
    rows=list(cases(kind))
    results=Counter(total=len(rows))
    for op in range(3):
        subset=[v for v in rows if v[2]==op]
        z,c=(None,None)
        for i in range(0,len(subset),64):
            items=subset[i:i+64]
            w=[1 if s=="@" else VOCAB[s] for s in P[NEURAL_OPERATION[op]][0]]
            x=torch.tensor([bits(a,width) for a,b,_,_ in items])
            y=torch.tensor([[bits(b,width)] for a,b,_,_ in items])
            t=torch.tensor([[w+[0]*(6-len(w))]]*len(items))
            z,c,_=net(x,y,t)
            digits=z[:,0].argmax(-1)
            top=c[:,0,-1].argmax(-1)
            for j,(a,b,_,expected) in enumerate(items):
                pred=int("".join(str(int(x)) for x in reversed(digits[j])))
                tag="unsupported" if top[j]!=1 else "correct" if pred==expected else "wrong"
                results[tag]+=1
                results[f"op{op}_{tag}"]+=1
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    begin=perf_counter()
    f=arithmetic(a.weights)
    rows={}
    for g in ("small_leading","zero_stress","high_normal"):
        for width in ((3,8) if g!="high_normal" else (8,)):
            rows[g+"/"+str(width)]=model(f,g,width)
    print(json.dumps(dict(panels=rows,wall_seconds=perf_counter()-begin),indent=2))
