"""Scratch recurrent Horn transition with explicit conjunction and verification."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np

from train import atomic_npz


def sigmoid(v):
    return 1/(1+np.exp(-np.clip(v,-30,30)))


def forward(w,view):
    a,b,c,d=w
    return sigmoid(np.tanh(view@a+b)@c+d)


def fit(seed,ablate):
    data=np.asarray(list(product((0.,1.),repeat=3)),np.float32)
    # first bit says whether second prerequisite is required, then two premise bits
    expected=data[:,1]*(1-data[:,0]+data[:,0]*data[:,2])
    x=np.repeat(data,80,axis=0)
    y=np.repeat(expected,80)
    if ablate:
        x[:,0]=0
    r=np.random.default_rng(seed)
    a=r.normal(0,.11,(3,10)).astype(np.float32)
    b=np.zeros(10,np.float32)
    c=r.normal(0,.12,10).astype(np.float32)
    d=np.array(0.,np.float32)
    start=perf_counter()
    for _ in range(750):
        v=np.tanh(x@a+b)
        f=(sigmoid(v@c+d)-y)/len(y)
        h=f[:,None]*c[None,:]*(1-v*v)
        a-=.75*(x.T@h+.001*a)
        b-=.75*h.sum(axis=0)
        c-=.75*(v.T@f+.001*c)
        d-=.75*f.sum()
    return (a,b,c,d),perf_counter()-start


def symbolic(size,facts,rules,max_rounds=None):
    thought=set(facts)
    for cycle in range(size if max_rounds is None else max_rounds):
        later=thought|{c for a,b,c in rules if a in thought and (b is None or b in thought)}
        if later==thought:
            break
        thought=later
    return frozenset(thought)


def recurrent(w,size,facts,rules,rounds,*,project=False,ablate=False):
    z=np.zeros(size,np.float32)
    z[list(facts)]=1
    if not rules:
        return frozenset(np.flatnonzero(z>=.5))
    aa=np.asarray([a for a,b,c in rules],dtype=np.intp)
    bb=np.asarray([0 if b is None else b for a,b,c in rules],dtype=np.intp)
    cc=np.asarray([c for a,b,c in rules],dtype=np.intp)
    allowed=np.asarray([b is not None for a,b,c in rules],np.float32)
    factor=0*allowed if ablate else allowed
    for _ in range(rounds):
        inp=np.stack((factor,z[aa],z[bb]*allowed),axis=1)
        p=forward(w,inp)
        if project:
            p=(p>=.5).astype(np.float32)
        out=z.copy()
        np.maximum.at(out,cc,p)
        if project and np.array_equal(out,z):
            break
        z=out
    return frozenset(np.flatnonzero(z>=.5).tolist())


def panels(seed,mode,count):
    r=random.Random(seed)
    for _ in range(count):
        if mode=='chain':
            n=r.randrange(20,49)
            o=r.sample(range(n),n)
            e=tuple((o[k],None,o[k+1]) for k in range(n-1))
            facts={o[0]}
        elif mode=='and-block':
            n=r.randrange(9,20)
            o=r.sample(range(n),n)
            e=((o[0],o[1],o[2]),)+tuple((o[k],None,o[k+1]) for k in range(2,n-1))
            facts={o[0]} if r.randrange(2) else {o[0],o[1]}
        elif mode=='cycle':
            n=r.randrange(7,15)
            e=tuple((k,None,(k+1)%n) for k in range(n))
            facts=set()
        else:
            n=r.randrange(15,33)
            e=tuple((r.randrange(n),None if r.randrange(2) else r.randrange(n),r.randrange(n))
                    for _ in range(3*n))
            facts=set(r.sample(range(n),r.randrange(0,6)))
        yield n,facts,e


def run(out,weights):
    t,cpu=perf_counter(),process_time()
    modes=('chain','and-block','cycle','noisy')
    check={k:list(panels(597581+i*263,k,96)) for i,k in enumerate(modes)}
    rs={}
    values={}
    for seed in (7,23,47):
        for ablate in (False,True):
            label=f's{seed}_{"ablate" if ablate else "full"}'
            w,tr=fit(seed,ablate)
            for j,x in enumerate(w):values[f'{label}_{j}']=x
            local=np.array(list(product((0.,1.),repeat=3)),np.float32)
            labels=local[:,1]*(1-local[:,0]+local[:,0]*local[:,2])
            if ablate:local[:,0]=0
            counts={}
            for k,test in check.items():
                stats=Counter(cases=0,projected_exact=0,raw_exact=0,truncated_symbolic=0,
                              raw_false_atoms=0,projection_false_atoms=0)
                for n,f,r in test:
                    gold=symbolic(n,f,r)
                    raw=recurrent(w,n,f,r,n,project=False,ablate=ablate)
                    proj=recurrent(w,n,f,r,n,project=True,ablate=ablate)
                    stats['cases']+=1
                    stats['projected_exact']+=proj==gold
                    stats['raw_exact']+=raw==gold
                    stats['truncated_symbolic']+=symbolic(n,f,r,3)==gold
                    stats['raw_false_atoms']+=len(raw-gold)
                    stats['projection_false_atoms']+=len(proj-gold)
                counts[k]=dict(stats)
            rs[label]=dict(train_wall_s=tr,one_step=int(np.count_nonzero((forward(w,local)>=.5)==labels)),
                           expected_steps=len(labels),panels=counts)
    atomic_npz(weights,values)
    result=dict(models=rs,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
