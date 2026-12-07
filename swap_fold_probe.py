"""Exact folded/matched parity controls including interleaving and timing."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

from swap_fold import fold
from swap_probability import distribution


def make(r,kind,n):
    rows=[]
    for j in range(n):
        if kind=='adjacent':
            edge=(j//5)%4*2
            a,b=edge,edge+1
        elif kind=='commuting':
            edge=j%4*2
            a,b=edge,edge+1
        else:
            a,b=r.sample(range(8),2)
        if r.randrange(2):
            a,b=b,a
        rows.append((a,b,r.choice((Q(0),Q(1,2),Q(1),Q(1,3),Q(2,5)))))
    return tuple(rows)


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(961381)
    tests={}
    for name in ('adjacent','commuting','mixed'):
        row=Counter(cases=0,exact=0,steps_before=0,steps_after=0)
        for _ in range(168):
            moves=make(r,name,r.randrange(12,48))
            q=tuple(r.sample(range(8),2))
            a=distribution(8,moves,q)
            reduced=fold(moves,8)
            b=distribution(8,reduced,q)
            row['cases']+=1
            row['exact']+=a.status==b.status=='exact' and a.masses==b.masses
            row['steps_before']+=len(moves)
            row['steps_after']+=len(reduced)
        tests[name]=dict(row)
    large=[]
    for mode in ('adjacent','commuting','mixed'):
        moves=make(r,mode,1000)
        raw,folded=[],[]
        for _ in range(7):
            start=perf_counter()
            a=distribution(8,moves,(0,3))
            mid=perf_counter()
            cut=fold(moves,8)
            b=distribution(8,cut,(0,3))
            stop=perf_counter()
            raw.append(mid-start)
            folded.append(stop-mid)
        large.append(dict(mode=mode,raw=1000,folded=len(cut),exact=a.masses==b.masses and a.status==b.status=='exact',
                          original_s=median(raw),with_fold_s=median(folded),
                          original_steps=a.transitions,with_fold_steps=b.transitions))
    return dict(tests=tests,scale=large,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in d['tests'].values())
    assert all(x['exact'] for x in d['scale'])
