"""Forward-check shared sensor errors against independent marginal fusion."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
from noisy_probability import inferred
from sensor_dependence import independent_marginals,joint_likelihood


def direct(events,reported,shared,private):
    m=z=zz=Q(0)
    for bits in product((False,True),repeat=len(events)):
        n=v=0
        p=Q(1)
        for (a,b,w),on in zip(events,bits):
            n+=a*on
            v+=b*on
            p*=w if on else 1-w
        for e,l in shared.items():
            matches=l
            for r,g in zip(reported,private,strict=True):
                matches*=g.get(r-n-e,0)
            w=p*matches
            m+=w
            z+=w*v
            zz+=w*v*v
    return (m,z/m,zz/m-(z/m)**2) if m else (m,None,None)


def panels(seed,mode,count):
    r=random.Random(seed)
    for _ in range(count):
        e=tuple((1,r.randrange(2,24),r.choice((Q(1,3),Q(1,2),Q(3,4)))) for _ in range(6))
        n=r.randrange(1,6)
        if mode=='duplicate':
            h={-1:Q(1,4),0:Q(1,2),1:Q(1,4)}
            g=({0:Q(1)},)*3
            y=(n,n,n)
        elif mode=='impossible':
            h={-2:Q(1,2),2:Q(1,2)}
            g=({0:Q(1)},)*2
            y=(n-2,n+2)
        elif mode=='independent':
            h={0:Q(1)}
            g=({-1:Q(1,4),0:Q(1,2),1:Q(1,4)},)*2
            y=(n,n+1)
        else:
            h={-1:Q(1,3),0:Q(2,3)}
            g=({0:Q(1,2),1:Q(1,2)},{-1:Q(1,3),0:Q(2,3)})
            y=(n+1,n) if mode=='mixed' else (n,n+1)
        yield e,y,h,g


def run():
    start,cpu=perf_counter(),process_time()
    out={}
    for i,k in enumerate(('duplicate','impossible','independent','mixed','mixed_conflict')):
        stats=Counter(cases=0,correct=0,impossible=0,incorrect_independent_mass=0,
                      incorrect_independent_mean=0,false_positives=0)
        for e,y,h,g in panels(251782+i*379,k,192):
            gold=direct(e,y,h,g)
            a=inferred(e,joint_likelihood(y,h,g))
            b=inferred(e,independent_marginals(y,h,g))
            stats['cases']+=1
            stats['correct']+=(a.evidence,a.mean,a.variance)==gold
            stats['impossible']+=a.status=='impossible'
            stats['incorrect_independent_mass']+=b.evidence!=gold[0]
            stats['incorrect_independent_mean']+=b.mean!=gold[1]
            stats['false_positives']+=a.status=='impossible' and b.status=='exact'
        out[k]=dict(stats)
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(s['cases']==s['correct'] for s in d['panels'].values())
