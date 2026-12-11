"""Certified dual/objective-residue caps for bounded two-variable integer search."""
import argparse
import collections
import itertools
import math
import random
import statistics
import time
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_fibers_v638 import nonconstant_fiber
from research_congruence_opt_v637 import optimize,threshold
from research_congruence_projection_v630 import intersect


def cap(box,lo,hi,a,b):
    x0,x1,y0,y1=box
    hs=[(1,0,x1),(-1,0,-x0),(0,1,y1),(0,-1,-y0)]
    hs.extend((A,-d,-B) for A,B,d in lo)
    hs.extend((-A,d,B) for A,B,d in hi)
    result=(Fraction(max(a*x0,a*x1)+max(b*y0,b*y1)),None)
    for (A,B,C),(D,E,F) in itertools.combinations(hs,2):
        det=A*E-D*B
        if not det:
            continue
        l=Fraction(a*E-D*b,det)
        m=Fraction(A*b-a*B,det)
        if l<0 or m<0:
            continue
        z=l*C+m*F
        if z < result[0]:
            result=z,(l,m,(A,B,C),(D,E,F))
    z,w=result
    if w:
        l,m,(A,B,C),(D,E,F)=w
        assert l*A+m*D==a and l*B+m*E==b and l*C+m*F==z
    return math.floor(z)


def fast(rows,box,lo,hi,a,b):
    origlo,orighi=lo,hi
    L=intersect(rows)
    if L is None:
        return None,0
    if not (a or b):
        return optimize(rows,box,lo,hi,(0,0)),None
    x0,x1,y0,y1=box
    r,p,s,k,q=L
    mod=math.gcd(a*p+b*k,b*q)
    offset=(a*r+b*s)%mod
    upper=cap(box,lo,hi,a,b)
    low=min(a*x0,a*x1)+min(b*y0,b*y1)
    highidx=(upper-offset)//mod
    lowidx=(low-offset+mod-1)//mod
    if highidx<lowidx:
        return None,0
    # A nonempty fiber attained at the largest possible bucket is optimal by weak duality.
    Z=offset+mod*highidx
    tied=nonconstant_fiber(rows,box,origlo,orighi,a,b,Z)
    if tied is not None:
        return (Z,tied[0],tied[2]),0
    highidx-=1
    lo=[(0,y0,1),*lo]
    hi=[(0,y1,1),*hi]
    if highidx<lowidx:
        return None,0
    calls=1
    if not threshold(L,x0,x1,lo,hi,a,b,offset+mod*lowidx):
        return None,calls
    while lowidx<highidx:
        m=(lowidx+highidx+1)//2
        calls+=1
        if threshold(L,x0,x1,lo,hi,a,b,offset+mod*m):
            lowidx=m
        else:
            highidx=m-1
    Z=offset+mod*lowidx
    tied=nonconstant_fiber(rows,box,origlo,orighi,a,b,Z)
    assert tied is not None
    return (Z,tied[0],tied[2]),calls


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(251452)
    stats=collections.Counter()
    small_old=[]
    small_new=[]
    for _ in range(1700):
        a,b=rng.choice([(2,0),(0,-4),(-9,4),(8,1),(1,1),(9,6),(-7,-3)])
        known=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-16,16),rng.randint(1,11)) for _ in range(rng.randrange(4))]
        box=(-9,8,-9,7)
        L=[(rng.randint(-8,8),rng.randint(-19,19),rng.randint(1,8)) for _ in range(rng.randrange(4))]
        H=[(rng.randint(-8,8),rng.randint(-19,19),rng.randint(1,8)) for _ in range(rng.randrange(4))]
        t=time.process_time_ns()
        ref=optimize(known,box,L,H,(a,b))
        u=time.process_time_ns()
        got,calls=fast(known,box,L,H,a,b)
        v=time.process_time_ns()
        assert ref==got
        small_old.append(u-t)
        small_new.append(v-u)
        stats["feasible"]+=got is not None
        stats["feasible_solved_at_certified_top"]+=got is not None and calls==0
        stats["calls"]+=calls
    wide_old=[]
    wide_new=[]
    wide=10**42
    for i in range(20):
        shift=10**27+101*i
        box=(-wide,wide,-wide,wide)
        # Make the box broad while optimal x+y is capped by two halfspaces.
        # x <= shift, y <= shift and x == shift-1 (mod 7)
        rows=[(1,0,shift-1,7)]
        L=[]
        H=[(-1,2*shift-1,1),(1,1,1)]
        a=b=10**28+3
        t=time.process_time_ns()
        ref=optimize(rows,box,L,H,(a,b))
        u=time.process_time_ns()
        got,calls=fast(rows,box,L,H,a,b)
        v=time.process_time_ns()
        assert ref==got and got[0]==a*(2*shift-1)
        wide_old.append(u-t)
        wide_new.append(v-u)
        stats["wide_threshold_calls"]+=calls
    atomic(args.out,dict(route="certified_dual_and_lattice_bound_not_language",checks=1700,wide_cases=20,
        counters=dict(stats),small_old_process_ns_median=statistics.median(small_old),
        small_new_process_ns_median=statistics.median(small_new),
        wide_old_process_ns_median=statistics.median(wide_old),
        wide_new_process_ns_median=statistics.median(wide_new)))
if __name__=="__main__":
    main()
