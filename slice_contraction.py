"""Recheck continuous relevance using a monotone cubic contraction."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np

from learned_slice import panels,predict,reference
from slice_certificate import continuous_band,modes


def smooth(x):
    return x*x*(3-2*x)


def trace(weights,n,seq,query,mode,*,noise=0.,seed=0):
    u=np.arange(n)
    rng=np.random.default_rng(seed)
    h=np.zeros(n,np.float32)
    h[query]=1.
    for d,src in reversed(seq):
        z=np.stack((h,np.full(n,h[d],np.float32),u==d,np.isin(u,src)),axis=1)
        h=predict(z,weights)
        if mode=='cubic':
            h=smooth(h)
        elif mode=='round':
            h=(h>=.5).astype(np.float32)
        if noise:
            h=np.clip(h+rng.uniform(-noise,noise,size=n).astype(np.float32),0.,1.)
    return frozenset(np.flatnonzero(h>=.5).tolist())


def run(weights,out):
    start,cpu=perf_counter(),process_time()
    test=list(panels(5129181,15,512,24,'mixed'))
    data={}
    day={}
    with np.load(weights,allow_pickle=False) as ck:
        for seed in (7,23,47):
            base=tuple(ck[f's{seed}_full_{j}'] for j in range(4))
            checks={}
            for mode,w in modes(base):
                checks[mode]={str(eps):{
                    'raw':continuous_band(w,eps),'cubic':continuous_band(w,eps,smooth)
                } for eps in (.025,.05,.10,.20)}
                if mode not in ('float32','int4_sim'):
                    continue
                cases={}
                for nmode in ('raw','cubic','round'):
                    s=Counter(n=len(test),exact=0,omitted=0)
                    for i,(n,seq,q) in enumerate(test):
                        y=trace(w,n,seq,q,nmode,noise=.02,seed=19013+i)
                        ref=reference(n,seq,q)
                        s['exact']+=y==ref
                        s['omitted']+=not ref<=y
                    cases[nmode]=dict(s)
                day[f'{seed}_{mode}']=cases
            data[str(seed)]=checks
    result=dict(interval_checks=data,stress_test=day,noise=.02,wall_s=perf_counter()-start,
                 cpu_s=process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)
