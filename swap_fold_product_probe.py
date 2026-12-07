"""Measure lazy bit parity for disjoint and densely interfering schedules."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time
from swap_fold import fold,fold_product
from swap_fold_probe import make
from swap_probability import distribution


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(671919)
    sm=Counter(cases=0,exact=0)
    for mode in ('adjacent','commuting','mixed'):
        for _ in range(160):
            w=make(r,mode,r.randrange(8,130))
            sm['cases']+=1
            sm['exact']+=fold(w,8)==fold_product(w,8)
    scale=[]
    for mode in ('commuting','mixed'):
        for size in (1000,5000):
            moves=make(r,mode,size)
            result={}
            masses={}
            for name,fn in (('fraction_fold',fold),('integer_fold',fold_product)):
                times=[]
                for _ in range(7):
                    a=perf_counter()
                    f=fn(moves,8)
                    b=perf_counter()
                    result.setdefault(name,[]).append(b-a)
                masses[name]=distribution(8,f,(0,3))
            scale.append(dict(mode=mode,steps=size,after=len(f),
                              fold_time={k:median(v) for k,v in result.items()},
                              exact=masses['fraction_fold'].masses==masses['integer_fold'].masses
                              and all(v.status=='exact' for v in masses.values())))
    closed=fold_product(((0,1,Q(1,997)),)*1800,2,bit_cap=2048)
    return dict(smoke=sm,scales=scale,bit_cap_refused=closed is None,cpu_s=process_time()-cpu,
                wall_s=perf_counter()-t,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert d['smoke']['cases']==d['smoke']['exact'] and d['bit_cap_refused']
    assert all(z['exact'] for z in d['scales'])
