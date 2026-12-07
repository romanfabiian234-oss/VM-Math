"""Fit a tiny generative mixture which scales evidence with calibration length."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np

from sensor_calibration import bayes,examples,score,sigmoid
from train import atomic_npz

GRID=np.array((.2,.4,.6,.8),np.float64)


def likelihood(pairs):
    n=len(pairs)
    k=sum(a==b for a,b in pairs)
    p=(1+GRID)/2
    q=1-p
    return np.logaddexp(k*np.log(p)+(n-k)*np.log(q),k*np.log(q)+(n-k)*np.log(p))+(n-1)*np.log(2)


def softmax(a):
    q=np.exp(a-a.max())
    return q/q.sum()


def fit(rows,seed):
    x=np.array([likelihood(z) for z,_ in rows])
    y=np.array([k for _,k in rows],np.float64)
    w=np.random.default_rng(seed).normal(0,.07,len(GRID))
    start=perf_counter()
    for _ in range(500):
        prior=softmax(w)
        f=x+np.log(prior)[None,:]
        norm=np.logaddexp.reduce(f,axis=1,keepdims=True)
        model=sigmoid(norm[:,0])
        weights=np.exp(f-norm)
        w-=.6*(np.mean((model-y)[:,None]*(weights-prior[None,:]),axis=0)+.0005*w)
    return w,perf_counter()-start


def apply(pairs,w):
    prior=softmax(w)
    return sigmoid(np.logaddexp.reduce(likelihood(pairs)+np.log(prior)))


def run(out,ck):
    t,cpu=perf_counter(),process_time()
    fixed=sum((list(examples(572219+i*517,420,n,Q(2,3))) for i,n in enumerate((6,12,18))),[])
    varied=sum((list(examples(572219+i*517,315,n,rho))
                for i,(n,rho) in enumerate(((6,Q(1,5)),(12,Q(2,5)),(18,Q(3,5)),(12,Q(4,5))))),[])
    specs=(('weak_new',24,Q(1,4),'both',False),('strong_new',48,Q(4,5),'both',False),
           ('long_typical',64,Q(2,3),'both',False),('short_unseen',8,Q(3,5),'both',False),
           ('negative_sign',24,Q(4,5),'negative',False),('biased',24,Q(2,3),'positive',True))
    panels={k:list(examples(521919+311*i,300,n,p,s,b))
            for i,(k,n,p,s,b) in enumerate(specs)}
    rs={}
    chk={}
    for mode,data in (('fixed',fixed),('varied',varied)):
        for seed in (7,23,47):
            w,elapsed=fit(data,seed)
            key=f'{mode}_{seed}'
            chk[key]=w
            rs[key]=dict(train_wall_s=elapsed,prior=softmax(w).tolist(),
                         panels={n:score(x,lambda z:apply(z,w)) for n,x in panels.items()})
    with_known={k:score(panels[k],lambda z:bayes(z,p)) for k,_,p,_,_ in specs}
    with_assumed={k:score(panels[k],lambda z:bayes(z,Q(2,3))) for k in panels}
    atomic_npz(ck,chk)
    data=dict(models=rs,knowing_true_strength=with_known,assuming_fixed_strength=with_assumed,
              invalid_symmetric_panel='biased',cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
              peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
