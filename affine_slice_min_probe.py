"""Held-out rational slices with independently known quartic minima."""
from collections import Counter
from fractions import Fraction as Q
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
import json
from affine_box import affine as A
from affine_slice_min import minimize,verify
from constrained_box import seek,check


def run():
    begin=process_time()
    counts=Counter()
    exact_time=generic_time=0.0
    spans=[]
    for n in range(1,51):
        s=Q(n,53)
        a=Q(1+n%5,7)
        # (x*x-a)^2 + (y+s*x-1/13)^2. The second term is zero
        # on the supplied line, both real roots lie in the closed box.
        c=Q(1,13)
        p={(4,0):1,(2,0):s*s-2*a,(0,2):1,(1,1):2*s,
           (0,1):-2*c,(1,0):-2*c*s,(0,0):c*c+a*a}
        b=((-1,1),(-2,2))
        gs=(A(s,1,-c),A(-s,-1,c),A(1,0,0))
        tol=Q(1,10000)
        t=perf_counter()
        r=minimize(p,b,gs,tol=tol)
        assert r is not None and verify(p,b,gs,r,tol=tol) and r.lo<=0<=r.hi
        assert r.hi-r.lo<=tol
        exact_time+=perf_counter()-t
        spans.append(r.hi-r.lo)
        counts[r.status]+=1
        t=perf_counter()
        raw=seek(p,b,gs,budget=24,tol=tol)
        assert check(p,b,gs,raw,tol=tol)
        assert raw.lower<=0 and (raw.upper is None or 0<=raw.upper)
        generic_time+=perf_counter()-t
        counts["generic_"+raw.status]+=1
    return dict(cases=50,**counts,tolerance="1/10000",
                max_width=float(max(spans)),slice_ms=1000*exact_time,
                generic_ms=1000*generic_time,cpu_seconds=process_time()-begin,
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
