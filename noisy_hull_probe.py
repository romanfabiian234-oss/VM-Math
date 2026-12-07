"""Crosscheck the upper hull against all mixture pairs, including scale."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

from noisy_variance import moments_bound
from noisy_variance_hull import hull_bound
from noisy_variance_probe import variance


def stats(points,solver,repeat):
    out=[]
    for _ in range(repeat):
        begin=perf_counter()
        d=solver(points)
        out.append(perf_counter()-begin)
    return d,median(out)


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(45191718)
    rest=Counter(trials=0,exact=0,witness_valid=0)
    for j in range(480):
        n=r.randrange(2,26)
        d=tuple((Q(r.randrange(-18,50),r.randrange(1,6)),Q(r.randrange(0,16),r.randrange(1,6)))
                for _ in range(n))
        a=moments_bound(d)
        b=hull_bound(d)
        rest['trials']+=1
        rest['exact']+=(a.status,a.low,a.high)==(b.status,b.low,b.high)
        u,v,f=b.witness
        w=[Q(0)]*n
        w[u]+=1-f
        w[v]+=f
        rest['witness_valid']+=variance(d,w)==b.high
    scale=[]
    for n in (8,32,64):
        d=tuple((Q(r.randrange(-99,100)),Q(r.randrange(1,40),3)) for _ in range(n))
        a,p=stats(d,moments_bound,9)
        b,q=stats(d,hull_bound,9)
        scale.append(dict(models=n,pairs_s=p,hull_s=q,equal=(a.low,a.high)==(b.low,b.high)))
    d=tuple((Q(j),Q(0)) for j in range(1024))
    a,q=stats(d,hull_bound,7)
    return dict(trials=rest,scale=scale,long=dict(models=len(d),hull_s=q,correct=a.high==Q(1023**2,4)),
                cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert d['trials']['trials']==d['trials']['exact']==d['trials']['witness_valid']
    assert all(z['equal'] for z in d['scale']) and d['long']['correct']
