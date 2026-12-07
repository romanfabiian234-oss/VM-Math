"""Verify endpoint tightness, random mixture containment, and contradictions."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from noisy_bounds import bound_means
from noisy_probability import additive_likelihood,inferred
from noisy_probability_probe import oracle

SCENARIOS=(
 {-1:Q(1,4),0:Q(1,2),1:Q(1,4)},
 {-1:Q(1,7),0:Q(5,7),1:Q(1,7)},
 {-1:Q(0),0:Q(2,5),1:Q(3,5)},
)


def case(r,mode):
    n=r.randrange(4,8)
    e=tuple((1,r.randrange(-9,28),r.choice((Q(1,2),Q(1,3),Q(1,5),Q(4,5)))) for _ in range(n))
    report=r.randrange(1,n)
    if mode=='impossible':
        report=n+10
    elif mode=='zero_evidence':
        report=n+1
    elif mode=='constant':
        e=tuple((a,0,p) for a,b,p in e)+((0,4,Q(1)),)
    return e,report,r.randrange(-5,7)


def run():
    t,cpu=perf_counter(),process_time()
    rng=random.Random(231041811)
    out={}
    for mode in ('varying','impossible','zero_evidence','constant'):
        s=Counter(cases=0,correct=0,range=0,proved=0,impossible=0,mixtures=0,
                  outside=0,unconditional_point_wrong=0)
        for _ in range(144):
            e,report,base=case(rng,mode)
            laws=[additive_likelihood(report,z) for z in SCENARIOS]
            value=bound_means(e,laws,base=base)
            ref=[oracle(e,report,z,base) for z in SCENARIOS]
            means=[m for p,m,v in ref if p]
            ref_range=(min(means),max(means)) if means else (None,None)
            s['cases']+=1
            s['correct']+=(value.min_mean,value.max_mean)==ref_range and (
                value.min_probability,value.max_probability)==(min(a[0] for a in ref),max(a[0] for a in ref))
            s[value.status]+=1
            s['unconditional_point_wrong']+=bool(means and ref[0][1]!=ref[-1][1])
            for _ in range(3):
                coeff=[rng.randrange(0,9) for _ in laws]
                if not sum(coeff):coeff[0]=1
                keys=set().union(*(law.keys() for law in laws))
                weighted={k:sum(Q(a,sum(coeff))*law.get(k,0) for a,law in zip(coeff,laws))
                          for k in keys}
                x=inferred(e,weighted,base=base)
                if x.status=='exact':
                    s['mixtures']+=1
                    s['outside']+=not (value.min_mean<=x.mean<=value.max_mean)
        out[mode]=dict(s)
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['correct'] and not x['outside'] for x in d['panels'].values())
