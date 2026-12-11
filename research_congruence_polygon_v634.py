"""Exact counts below/above rational affine envelopes on an affine lattice."""
import argparse
import collections
import itertools
import random
import statistics
import time
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_bounds_v631 import floor_sum


def restrict(lo,hi,A,B):
    """Intersect integer interval with A*t+B >= 0."""
    if A>0:
        lo=max(lo,-(B//A))
    elif A<0:
        hi=min(hi,B//(-A))
    elif B<0:
        lo=hi+1
    return lo,hi


def difference(top,bottom):
    a,b,d=top
    A,B,D=bottom
    return a*D-A*d,b*D-B*d


def count_polygon(lattice,xlo,xhi,lower,upper):
    """Every lower/upper is (a,b,d>0) and means y>=/<= (a*x+b)/d.
    Fixed finite integer x interval; output is count of ordered pairs.
    """
    if not lower or not upper or any(d<=0 for a,b,d in lower+upper):
        raise ValueError("finite envelopes with positive denominators required")
    if lattice is None:
        return 0
    r,p,s,k,q=lattice
    lo=(xlo-r+p-1)//p
    hi=(xhi-r)//p
    if lo>hi:
        return 0
    bottoms=[(a*p,a*r+b,d) for a,b,d in lower]
    tops=[(a*p,a*r+b,d) for a,b,d in upper]
    total=0
    for j,bot in enumerate(bottoms):
        l,h=lo,hi
        for j2,other in enumerate(bottoms):
            A,B=difference(bot,other)
            l,h=restrict(l,h,A,B-int(j2<j))
        if l>h:
            continue
        for i,top in enumerate(tops):
            L,H=l,h
            for i2,other in enumerate(tops):
                A,B=difference(other,top)
                L,H=restrict(L,H,A,B-int(i2<i))
            A,B=difference(top,bot)
            L,H=restrict(L,H,A,B) # real vertical corridor cannot be reversed
            if L>H:
                continue
            n=H-L+1
            a,b,d=top
            A,B,D=bot
            total+=n+floor_sum(n,d*q,a-d*k,(a-d*k)*L+b-d*s)+floor_sum(n,D*q,D*k-A,(D*k-A)*L+D*s-B)
    assert total>=0
    return total


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(648781)
    stats=collections.Counter()
    for _ in range(2400):
        x0,x1=sorted(rng.sample(range(-12,13),2))
        lower=[(0,-18,1)]
        upper=[(0,18,1)]
        for lines in (lower,upper):
            lines.extend((rng.randint(-6,6),rng.randint(-16,16),rng.randint(1,7)) for j in range(rng.randrange(5)))
            if rng.randrange(4)==0:
                a,b,d=rng.choice(lines)
                lines.append((2*a,2*b,2*d))
                stats["duplicate_rational_lines"]+=1
        rows=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-9,9),rng.randint(1,9))
              for i in range(rng.randrange(4))]
        L=intersect(rows)
        expected=sum(all(d*y>=a*x+b for a,b,d in lower) and all(d*y<=a*x+b for a,b,d in upper)
                  and all((a*x+b*y-c)%m==0 for a,b,c,m in rows)
                  for x,y in itertools.product(range(x0,x1+1),range(-18,19)))
        assert count_polygon(L,x0,x1,lower,upper)==expected
        rng.shuffle(lower)
        rng.shuffle(upper)
        assert count_polygon(L,x0,x1,lower,upper)==expected
        stats["nonempty"]+=expected>0
    # Same lattice and sloping integer bounds for both paths.
    n=240_000
    rows=[(2181,-1,4,8191)]
    p=intersect(rows)
    lower=[(-1,7000,6),(1,-33_333,4)]
    upper=[(5,50_000,11),(0,63_019,1)]
    baseline=[]
    fast=[]
    for i in range(5):
        t=time.process_time_ns()
        hits=0
        for x in range(n):
            lo=max(-((-(a*x+b))//d) for a,b,d in lower)
            hi=min((a*x+b)//d for a,b,d in upper)
            r=(2181*x-4-lo)%8191
            hits+=max(0,(hi-lo-r)//8191+1)
        u=time.process_time_ns()
        new=count_polygon(p,0,n-1,lower,upper)
        v=time.process_time_ns()
        assert new==hits
        baseline.append(u-t)
        fast.append(v-u)
    atomic(args.out,dict(route="exact_polygon_count_not_language",comparisons=2400,
        generated_checks=dict(stats),paired_columns=n,paired_repeats=5,exact_count=hits,
        scan_process_ns_median=statistics.median(baseline),
        envelope_process_ns_median=statistics.median(fast)))
if __name__=="__main__":
    main()
