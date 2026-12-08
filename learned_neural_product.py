"""Compose a frozen neural digit multiplier and adder, without arithmetic fallback."""
import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from audit_neural_plan_execution import arithmetic
from learned_arithmetic_chain import P,VOCAB


def words(op,l):
    ids=[1 if w=="@" else VOCAB[w] for w in P[op][0]]
    return torch.tensor(ids+[0]*(6-len(ids))).expand(l,1,-1)


@torch.no_grad()
def product(nn,left,right):
    """Inputs are equally wide LSD-first digit arrays. Output can decline on overflow."""
    if left.ndim!=2 or right.shape!=left.shape:
        raise ValueError("invalid digit arrays")
    n,w=left.shape
    good=torch.ones(n,dtype=torch.bool)
    acc=torch.zeros_like(left)
    mw=words(3,n)
    aw=words(0,n)
    for j,digit in enumerate(right.unbind(1)):
        operand=torch.zeros(n,1,w,dtype=torch.long)
        operand[:,0,0]=digit
        y,c,_=nn(left,operand,mw)
        part=y[:,0].argmax(-1)
        good&=c[:,0,-1].argmax(-1)==1
        if j and bool(part[:,w-j:].any()):
            good&=~part[:,w-j:].any(1)
        placed=F.pad(part[:,:w-j],(j,0))
        z,k,_=nn(acc,placed[:,None],aw)
        good&=k[:,0,-1].argmax(-1)==1
        acc=z[:,0].argmax(-1)
    return acc,good


def digits(n,w):
    return list(map(int,str(n).zfill(w)[::-1]))


@torch.no_grad()
def audit(net,ranker):
    from learned_division_selector import run_digits
    ran=Random(844201)
    r={}
    for name,width,size in (("four_four",8,512),("six_six",12,512),("eight_eight",16,512)):
        k=width//2
        xs=[ran.randrange(10**k) for _ in range(size)]
        ys=[ran.randrange(10**k) for _ in range(size)]
        accept=correct=0
        for offset in range(0,size,64):
            a=xs[offset:offset+64]
            b=ys[offset:offset+64]
            out,ok=product(net,torch.tensor([digits(x,width) for x in a]),
                           torch.tensor([digits(y,width) for y in b]))
            for j,(x,y) in enumerate(zip(a,b)):
                accept+=int(ok[j])
                z=int("".join(str(int(c)) for c in reversed(out[j])))
                correct+=int(ok[j] and z==x*y)
        r[name]=dict(n=size,correct=correct,accepted=accept)
    size=640
    source=[ran.randrange(10**8) for _ in range(size)]
    source=[(x//100)*100 if i%2==0 else x for i,x in enumerate(source)]
    correct=wrong_exact=0
    for offset in range(0,len(source),80):
        a=source[offset:offset+80]
        q,t,valid=run_digits(ranker,net,torch.tensor([digits(x,8)[::-1] for x in a]),
                             torch.tensor([[1,0,0]]*len(a)))
        for i,x in enumerate(a):
            v=int("".join(map(str,q[i].tolist())))
            rem=int("".join(map(str,t[i].tolist())))
            correct+=int(valid[i] and (v,rem)==divmod(x,100))
            wrong_exact+=int(valid[i] and rem==0 and x%100!=0)
    r["divide_100"]=dict(n=size,correct=correct,false_exact=wrong_exact)
    return r


if __name__=="__main__":
    import numpy as np
    from learned_division_selector import Ranker
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arith",type=Path)
    p.add_argument("division",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    b=perf_counter()
    n=arithmetic(a.arith)
    ranker=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        ranker.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    print(json.dumps(dict(correctness=audit(n,ranker),wall_seconds=perf_counter()-b),indent=2))
