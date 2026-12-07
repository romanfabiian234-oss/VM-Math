"""Exact variance extrema and failure of independent vertex-only arithmetic."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from noisy_variance import moments_bound


def variance(points,weights):
    mean=sum(m*p for (m,v),p in zip(points,weights))
    second=sum((v+m*m)*p for (m,v),p in zip(points,weights))
    return second-mean*mean


def run():
    started,cpu=perf_counter(),process_time()
    r=random.Random(7390122)
    totals={}
    for mode in ('constant','widely_separated','mixed'):
        s=Counter(cases=0,vertex_max_wrong=0,mixtures=0,outside=0,witness_mismatch=0,min_mismatch=0)
        for _ in range(192):
            n=r.randrange(3,9)
            if mode=='constant':
                points=tuple((Q(7),Q(r.randrange(3,15))) for _ in range(n))
            elif mode=='widely_separated':
                points=tuple((Q(j*15-r.randrange(0,4)),Q(r.randrange(0,5))) for j in range(n))
            else:
                points=tuple((Q(r.randrange(-10,13),r.randrange(1,6)),Q(r.randrange(0,15),r.randrange(1,6)))
                             for j in range(n))
            got=moments_bound(points)
            s['cases']+=1
            s['vertex_max_wrong']+=got.high>max(v for m,v in points)
            s['min_mismatch']+=got.low!=min(v for m,v in points)
            i,j,t=got.witness
            weights=[Q(0)]*n
            weights[i]+=1-t
            weights[j]+=t
            s['witness_mismatch']+=variance(points,weights)!=got.high
            for _ in range(9):
                rnd=[r.randrange(0,10) for _ in range(n)]
                if not sum(rnd):rnd[0]=1
                var=variance(points,[Q(v,sum(rnd)) for v in rnd])
                s['mixtures']+=1
                s['outside']+=not got.low<=var<=got.high
        totals[mode]=dict(s)
    return dict(panels=totals,cpu_s=process_time()-cpu,wall_s=perf_counter()-started,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(v['outside']==v['witness_mismatch']==v['min_mismatch']==0 for v in d['panels'].values())
