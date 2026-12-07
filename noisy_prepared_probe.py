"""Measure one reusable prior table, including the memory/coverage tradeoff."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
from noisy_probability import additive_likelihood,inferred,posterior,prepare


def signature(r):
    return r.status,r.evidence,r.mean,r.variance


def run():
    start,cpu=perf_counter(),process_time()
    r=random.Random(64111911)
    result=[]
    for name,n,count,maximum in (('small',35,6,2),('overlap',128,48,4),
                                 ('wider',192,30,50),('single',128,1,4)):
        e=tuple((1,r.randrange(-90,171),r.choice((Q(1,2),Q(3,5),Q(1,3),Q(2,7)))) for _ in range(n))
        laws=[]
        for k in range(count):
            a=r.randint(0,maximum)
            p=Q(r.randint(1,8),10)
            borders=(-a,0,a) if a else (-1,0,1)
            law={borders[0]:p/2,borders[1]:1-p,borders[2]:p/2}
            laws.append(additive_likelihood(n//3+r.randrange(-maximum,maximum+1),law))
        t0=perf_counter()
        usual=[inferred(e,l) for l in laws]
        t1=perf_counter()
        p=prepare(e,set().union(*(x.keys() for x in laws)))
        many=[posterior(p,l) for l in laws]
        t2=perf_counter()
        result.append(dict(name=name,events=n,models=count,equal=all(signature(a)==signature(b)
                           for a,b in zip(usual,many)),usable=sum(x.status=='exact' for x in many),
                           recompute_s=t1-t0,reuse_s=t2-t1,recompute_peak=max(x.peak for x in usual),
                           reuse_peak=p.peak,recompute_work=sum(x.transitions for x in usual),reuse_work=p.work))
    return dict(results=result,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['equal'] for x in d['results'])
