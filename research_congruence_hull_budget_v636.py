"""Size-calibrated paired hull benchmark; separate large check with exact proof."""
import argparse
import collections
import random
import statistics
import time
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_polygon_v634 import count_polygon
from research_congruence_polygon_hull_v635 import envelope,fast_count


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    stats=collections.Counter()
    rng=random.Random(880631)
    for _ in range(1250):
        lo,hi=sorted(rng.sample(range(-61,62),2))
        lines=[]
        for want_max in (True,False):
            bounds=[(rng.randint(-11,11),rng.randint(-80,80),rng.randint(1,9))
                    for _ in range(rng.randint(1,10))]
            a,b,d=rng.choice(bounds)
            bounds.extend([(a*3,b*3,d*3),(a,b+1,d)])
            select=max if want_max else min
            en=envelope(bounds,lo,hi,want_max)
            uniform={x:Fraction(a*x+b,d) for x0,x1,(a,b,d) in en for x in range(x0,x1+1)}
            assert len(uniform)==hi-lo+1
            assert all(uniform[x]==select(Fraction(a*x+b,d) for a,b,d in bounds) for x in uniform)
            stats["envelope_integer_columns"]+=len(uniform)
            lines.append(bounds)
        known=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-12,12),rng.randint(1,17))
               for __ in range(rng.randrange(4))]
        L=intersect(known)
        assert fast_count(L,lo,hi,*lines)[0]==count_polygon(L,lo,hi,*lines)
        stats["paired_counts"]+=1

    def tangent(n):
        return [(2*i,-100*i*i,1) for i in range(n)], [(-2*i,100*i*i+2*100*n*n,1) for i in range(n)]
    n=96
    lower,upper=tangent(n)
    L=intersect([(119,-1,31,1009)])
    bounds=(L,0,100*(n-1),lower,upper)
    old=[]
    new=[]
    for _ in range(5):
        start=time.process_time_ns()
        a=count_polygon(*bounds)
        mid=time.process_time_ns()
        b,segments=fast_count(*bounds)
        end=time.process_time_ns()
        assert a==b and segments==2*n
        old.append(mid-start)
        new.append(end-mid)
    # With k=1,q=1,p=1, no modular constraint. At each integer x, the active i
    # is a nearest integer to x/100 with ties immaterial. Sum derivative-free
    # integer formulas via finite sums of x per cell, independently of hull code.
    wide=3072
    low,up=tangent(wide)
    hi=100*(wide-1)
    known=0
    for i in range(wide):
        x0=max(0,100*i-50)
        x1=min(hi,100*i+49)
        if x1>=x0:
            length=x1-x0+1
            known+=(200*(wide*wide+i*i)+1)*length-4*i*((x0+x1)*length//2)
    exact,segs=fast_count(intersect([]),0,hi,low,up)
    assert exact==known and segs==2*wide
    atomic(args.out,dict(route="exact_discrete_envelope_acceleration_not_language",checks=dict(stats),
        paired_lines=2*n,paired_active_segments=segments,paired_repeats=5,paired_exact_count=a,
        all_pairs_process_ns_median=statistics.median(old),
        hull_merge_process_ns_median=statistics.median(new),
        separately_checked_lines=2*wide,large_closed_form_agreement=True))
if __name__=="__main__":
    main()
