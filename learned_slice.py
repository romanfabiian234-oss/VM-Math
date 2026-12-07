"""Train a shared backward relevance gate, then verify repeated composition."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np

from affine_slice import Write,evaluate
from train import atomic_npz


def truth(prev,destination,is_dest,is_source):
    return (prev and not is_dest) or (destination and is_source)


def table():
    return np.array([e for e in product((0.,1.),repeat=4)
                     if not e[2] or e[0]==e[1]],np.float32)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def predict(x,w):
    a,b,c,d=w
    return sigmoid(np.tanh(x@a+b)@c+d)


def train(seed,ablate):
    r=np.random.default_rng(seed)
    x=table()
    y=np.array([truth(*map(bool,e)) for e in x],np.float32)
    # Keep all legal local cases, without training full sequences.
    x=np.repeat(x,32,axis=0)
    y=np.repeat(y,32)
    if ablate:
        x[:,1]=0.
    a=r.normal(0,.14,(4,10)).astype(np.float32)
    b=np.zeros(10,np.float32)
    c=r.normal(0,.10,10).astype(np.float32)
    d=np.array(0.,np.float32)
    start=perf_counter()
    for _ in range(700):
        h=np.tanh(x@a+b)
        p=sigmoid(h@c+d)
        e=(p-y)/len(y)
        dz=(e[:,None]*c[None,:])*(1-h*h)
        a-=.7*(x.T@dz+.001*a)
        b-=.7*dz.sum(axis=0)
        c-=.7*(h.T@e+.001*c)
        d-=.7*e.sum()
    return (a,b,c,d),perf_counter()-start


def rollout(w,n,seq,query,*,project=False,ablate=False):
    h=np.zeros(n,np.float32)
    h[query]=1
    for d,src in reversed(seq):
        x=np.stack((h,np.full(n,h[d] if not ablate else 0.,np.float32),
                     np.arange(n)==d,np.isin(np.arange(n),src)),axis=1)
        h=predict(x,w)
        if project:
            h=(h>=.5).astype(np.float32)
    return frozenset(np.flatnonzero(h>=.5).tolist())


def reference(n,seq,query):
    # Forward provenance sets are disjoint from the inference's reverse gate.
    s=[{i} for i in range(n)]
    for dst,sources in seq:
        s[dst]=set().union(*(s[i] for i in sources))
    return frozenset(s[query])


def panels(seed,n,steps,count,style):
    r=random.Random(seed)
    for i in range(count):
        seq=[]
        for j in range(steps):
            dst=r.randrange(n)
            if style=='transfer':
                src=tuple(r.sample(range(n),r.choice([1,1,2,3])))
            elif style=='minimal':
                src=tuple(r.sample(range(n),r.choice([0,1])))
            else:
                src=tuple(r.sample(range(n),r.randrange(4)))
            seq.append((dst,src))
        yield n,seq,r.randrange(n)


def run(out,weights):
    start,cpu=perf_counter(),process_time()
    rs={}
    ck={}
    cases={tag:list(panels(808188+i*417,n,step,num,style)) for i,(tag,n,step,num,style) in enumerate(
        [('few',4,5,120,'mixed'),('new_width',11,32,120,'mixed'),('long',7,240,48,'transfer'),
         ('minimal_writes',17,64,90,'minimal')])}
    for seed in (7,23,47):
        for ablate in (False,True):
            name=f's{seed}_{"ablate" if ablate else "full"}'
            w,t=train(seed,ablate)
            for j,k in enumerate(w):
                ck[f'{name}_{j}']=k
            x=table()
            y=np.array([truth(*map(bool,e)) for e in x],bool)
            if ablate:
                x[:,1]=0
            cl=predict(x,w)>=.5
            metrics={}
            for panel,episodes in cases.items():
                row=Counter(episodes=len(episodes),projected_exact=0,raw_exact=0,projected_unsound=0,raw_unsound=0)
                for n,seq,q in episodes:
                    gold=reference(n,seq,q)
                    p=rollout(w,n,seq,q,project=True,ablate=ablate)
                    raw=rollout(w,n,seq,q,project=False,ablate=ablate)
                    row['projected_exact']+=p==gold
                    row['raw_exact']+=raw==gold
                    row['projected_unsound']+=not gold<=p
                    row['raw_unsound']+=not gold<=raw
                metrics[panel]=dict(row)
            rs[name]=dict(train_wall_s=t,one_step_correct=int(np.count_nonzero(cl==y)),
                          one_step_total=len(y),panels=metrics)
    # Known footprint limit: syntactic dependencies can include cancelling terms.
    q=(Write(0,((1,1),(1,-1))),)
    exact=evaluate((0,2),(q,),0)
    control=dict(structural=sorted(reference(2,[(0,(1,1))],0)),
                 concrete=str(next(iter(exact.values))),symbolic_status=exact.status)
    atomic_npz(weights,ck)
    result=dict(results=rs,cancellation_control=control,wall_s=perf_counter()-start,
                cpu_s=process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
