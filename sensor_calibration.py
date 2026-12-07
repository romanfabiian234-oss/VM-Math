"""Scratch classifier versus an exact Bayes control for paired calibration errors."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np
from train import atomic_npz


def examples(seed,count,n,rho,orient='both',biased=False):
    r=random.Random(seed)
    for i in range(count):
        dependent=i%2==0
        s=r.choice((-1,1)) if orient=='both' else 1 if orient=='positive' else -1
        # Correlated class shares a sign with chance rho; the other draws
        # independently. With unbiased signs the marginals are identical.
        data=[]
        for _ in range(n):
            a=1 if r.random()<(0.85 if biased else 0.5) else -1
            b=(s*a if dependent and r.random()<float(rho) else
                1 if r.random()<(0.85 if biased else 0.5) else -1)
            data.append((a,b))
        yield tuple(data),dependent


def feature(pairs,mode):
    x,y=map(np.array,zip(*pairs))
    overlap=float(np.mean(x==y))
    a=float(np.mean(x))
    b=float(np.mean(y))
    add=(0.,0.,0.) if mode=='marginals' else (overlap-.5,abs(overlap-.5),4*(overlap-.5)**2)
    return np.array([a,b,abs(a),abs(b),1.,*add],np.float32)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


def fit(data,mode,seed):
    x=np.array([feature(a,mode) for a,_ in data])
    y=np.array([b for _,b in data],np.float32)
    w=np.random.default_rng(seed).normal(0,.04,x.shape[1]).astype(np.float32)
    t=perf_counter()
    for _ in range(800):
        z=sigmoid(x@w)
        w-=1.05*((x.T@(z-y))/len(y)+.0023*w)
    return w,perf_counter()-t


def bayes(pairs,rho):
    n=len(pairs)
    k=sum(a==b for a,b in pairs)
    p=(1+rho)/2
    q=(1-rho)/2
    independent=Q(1,2)**n
    common=((p**k*q**(n-k))+(q**k*p**(n-k)))/2
    return common/(common+independent)


def score(rows,fn):
    out=Counter(n=0,correct=0,false_dependence=0,false_independence=0)
    err=0.
    for z,known in rows:
        p=float(fn(z))
        pred=p>=.5
        out['n']+=1
        out['correct']+=pred==known
        out['false_dependence']+=pred and not known
        out['false_independence']+=not pred and known
        err+=(p-known)**2
    return dict(out)|dict(brier=err/len(rows))


def run(weights,out):
    t,cpu=perf_counter(),process_time()
    tdata=list(examples(193171,1400,12,Q(2,3)))
    definitions=(('short',6,Q(2,3),'both',False),('typical',12,Q(2,3),'both',False),
                 ('long',48,Q(2,3),'both',False),('weak',24,Q(1,4),'both',False),
                 ('reverse',24,Q(4,5),'negative',False),('biased',24,Q(2,3),'positive',True))
    test={n:list(examples(7189+i*1653,300,count,rho,orient,b))
          for i,(n,count,rho,orient,b) in enumerate(definitions)}
    rs={}
    state={}
    for seed in (7,23,47):
        for mode in ('marginals','paired'):
            w,tr=fit(tdata,mode,seed)
            k=f'{mode}_{seed}'
            state[k]=w
            rs[k]=dict(train_wall_s=tr,panels={n:score(x,lambda z:sigmoid(feature(z,mode)@w)) for n,x in test.items()})
    controls={name:score(test[name],lambda p:bayes(p,rho)) for name,_,rho,_,_ in definitions}
    atomic_npz(weights,state)
    out.write_text(json.dumps(dict(models=rs,bayes_under_stated_symmetric_law=controls,
                                invalid_bayes_panel='biased',cpu_s=process_time()-cpu,
                                wall_s=perf_counter()-t,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)
