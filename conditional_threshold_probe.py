"""Compare decided-tail compression with full outcome tables and enumeration."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from conditional_moments_probe import panel
from conditional_threshold import chance


def enumerate_tail(e,q,t,base):
    w=h=Q(0)
    for bits in product((False,True),repeat=len(e)):
        x,y,p=0,base,Q(1)
        for (a,b,d),active in zip(e,bits):
            x+=a*active
            y+=b*active
            p*=d if active else 1-d
        if x==q:
            w+=p
            h+=p*(y>=t)
    return (w,h/w) if w else (Q(0),None)


def run():
    begin,cpu=perf_counter(),process_time()
    r=random.Random(636127)
    checks=Counter(cases=0,exact=0,cap_correct=0)
    for k in ('ordinary','impossible'):
        for e,q,b in panel(6718131,k,144):
            threshold=r.randrange(-25,35)
            want=enumerate_tail(e,q,threshold,b)
            a=chance(e,q,threshold,base=b)
            plain=chance(e,q,threshold,base=b,collapse=False)
            low=chance(e,q,threshold,base=b,limit=3,max_work=80)
            checks['cases']+=1
            checks['exact']+=(a.evidence,a.tail)==want==(plain.evidence,plain.tail)
            checks['cap_correct']+=low.status=='unresolved' or (low.evidence,low.tail)==want
    big=[]
    for fixed,n in ((True,45),(False,45),(True,80)):
        e=tuple((1,(i%17)-4,Q(1,2)) for i in range(n))
        if fixed:
            t=-4*n if n<60 else n*25
        else:
            t=n//2
        q=n//4
        a=perf_counter()
        compressed=chance(e,q,t,limit=40_000)
        b=perf_counter()
        baseline=chance(e,q,t,collapse=False,limit=40_000)
        c=perf_counter()
        big.append(dict(n=n,threshold=t,status=compressed.status,exact=compressed.evidence==baseline.evidence
                        and compressed.tail==baseline.tail,compressed_peak=compressed.peak,
                        baseline_peak=baseline.peak,compressed_s=b-a,baseline_s=c-b))
    return dict(smoke=checks,scale=big,cpu_s=process_time()-cpu,wall_s=perf_counter()-begin,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    assert d['smoke']['cases']==d['smoke']['exact']==d['smoke']['cap_correct']
    assert all(z['status']=='exact' and z['exact'] for z in d['scale'])
