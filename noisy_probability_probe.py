"""Noisy report vs equality, using explicit forward outcomes and error law."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from conditional_moments import condition
from noisy_probability import additive_likelihood,inferred


def oracle(events,c,e,base):
    weight=first=second=Q(0)
    for flags in product((False,True),repeat=len(events)):
        n=0
        v=base
        p=Q(1)
        for (a,b,f),on in zip(events,flags):
            n+=a*on
            v+=b*on
            p*=f if on else 1-f
        prob=p*e.get(c-n,Q(0))
        weight+=prob
        first+=prob*v
        second+=prob*v*v
    if not weight:
        return Q(0),None,None
    mean=first/weight
    return weight,mean,second/weight-mean*mean


def panel(seed,mode,count):
    rng=random.Random(seed)
    for _ in range(count):
        e=tuple((rng.randrange(-3,6)*(2 if mode=='parity' else 1),rng.randrange(-13,28),
                 rng.choice((Q(1,2),Q(1,3),Q(4,5),Q(0),Q(1))))
                for j in range(rng.randint(5,9)))
        count=sum(a for a,b,p in e if p and (p==1 or rng.randrange(2)))
        if mode=='perfect':
            err={0:Q(1)}
        elif mode=='parity':
            count+=1
            err={1:Q(2,3),-1:Q(1,3)}
        else:
            err={-1:Q(1,5),0:Q(3,5),1:Q(1,5)}
        yield e,count,err,rng.randrange(-8,12)


def run():
    clock,cpu=perf_counter(),process_time()
    rs={}
    for i,k in enumerate(('perfect','parity','ordinary')):
        row=Counter(cases=0,confirms=0,exact=0,baseline_impossible=0,
                    baseline_mean_wrong=0,baseline_variance_wrong=0,capped_wrong=0)
        for e,n,err,base in panel(617983+i*937,k,144):
            likelihood=additive_likelihood(n,err)
            x=inferred(e,likelihood,base=base)
            expected=oracle(e,n,err,base)
            baseline=condition(e,n,base=base)
            budget=inferred(e,likelihood,base=base,limit=3,max_work=60)
            row['cases']+=1
            row['exact']+=(x.evidence,x.mean,x.variance)==expected
            row['confirms']+=x.status=='exact'
            row['baseline_impossible']+=x.status=='exact' and baseline.status=='impossible'
            row['baseline_mean_wrong']+=baseline.mean is not None and baseline.mean!=x.mean
            row['baseline_variance_wrong']+=baseline.variance is not None and baseline.variance!=x.variance
            row['capped_wrong']+=budget.status!='unresolved' and (budget.evidence,budget.mean,budget.variance)!=expected
        rs[k]=dict(row)
    return dict(panels=rs,wall_s=perf_counter()-clock,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and not x['capped_wrong'] for x in d['panels'].values())
