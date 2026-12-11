"""Exact bounded integer linear objective over a congruence lattice and polygon."""
import argparse
import collections
import itertools
import random
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_polygon_v634 import restrict
from research_congruence_polygon_hull_v635 import fast_count


def threshold(L,xlo,xhi,lower,upper,a,b,T):
    """Number of feasible pairs with integer objective a*x+b*y >= T."""
    if b>0:
        lower=lower+[(-a,T,b)]
    elif b<0:
        upper=upper+[(a,-T,-b)]
    else:
        xlo,xhi=restrict(xlo,xhi,a,-T)
    return fast_count(L,xlo,xhi,lower,upper)[0]


def optimize(rows,box,lower,upper,objective):
    """Exact value, one lex-first witness, and total ties; no extraction of text."""
    x0,x1,y0,y1=box
    lower=[(0,y0,1),*lower]
    upper=[(0,y1,1),*upper]
    a,b=objective
    L=intersect(rows)
    n=threshold(L,x0,x1,lower,upper,0,0,0)
    if n==0:
        return None
    lo=min(a*x0,a*x1)+min(b*y0,b*y1)
    hi=max(a*x0,a*x1)+max(b*y0,b*y1)
    while lo<hi:
        m=(lo+hi+1)//2
        if threshold(L,x0,x1,lower,upper,a,b,m):
            lo=m
        else:
            hi=m-1
    value=lo
    ties=threshold(L,x0,x1,lower,upper,a,b,value)
    assert threshold(L,x0,x1,lower,upper,a,b,value+1)==0
    A,B=x0,x1
    while A<B:
        m=(A+B)//2
        if threshold(L,x0,m,lower,upper,a,b,value):
            B=m
        else:
            A=m+1
    x=A
    A,B=y0,y1
    while A<B:
        m=(A+B)//2
        if threshold(L,x,x,lower,upper+[(0,m,1)],a,b,value):
            B=m
        else:
            A=m+1
    return value,(x,A),ties


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rng=random.Random(637518)
    counts=collections.Counter()
    objectives=[(-3,5),(-9,0),(0,4),(0,-11),(17,0),(0,0),(2,-3)]
    for i in range(1900):
        x0,x1=sorted(rng.sample(range(-14,15),2))
        y0,y1=sorted(rng.sample(range(-14,15),2))
        lo=[(rng.randint(-6,6),rng.randint(-12,12),rng.randint(1,7)) for _ in range(rng.randrange(4))]
        hi=[(rng.randint(-6,6),rng.randint(-12,12),rng.randint(1,7)) for _ in range(rng.randrange(4))]
        rows=[(rng.randint(-8,8),rng.randint(-8,8),rng.randint(-12,12),rng.randint(1,12))
              for _ in range(rng.randrange(5))]
        a,b=objectives[i%len(objectives)] if i%2 else (rng.randint(-20,20),rng.randint(-20,20))
        found=[(x,y) for x,y in itertools.product(range(x0,x1+1),range(y0,y1+1))
               if all(d*y>=c*x+e for c,e,d in lo) and all(d*y<=c*x+e for c,e,d in hi)
               and all((c*x+d*y-e)%m==0 for c,d,e,m in rows)]
        ans=optimize(rows,(x0,x1,y0,y1),lo,hi,(a,b))
        if not found:
            assert ans is None
            counts["empty"]+=1
            continue
        value=max(a*x+b*y for x,y in found)
        opts=[(x,y) for x,y in found if a*x+b*y==value]
        assert ans==(value,min(opts),len(opts))
        counts["multiple_optimizers"]+=len(opts)>1
        counts["nonconstant_multiple_optimizers"]+=len(opts)>1 and bool(a or b)
        counts["negative_max"]+=value<0
    W=10**30
    rows=[(3,-1,0,14)]
    # y<=x backed by box. Maximizing x+y reaches 2W only at (W,W).
    # Shift W to multiple of 7 so this corner is on the congruence lattice.
    W-=W%7
    assert optimize(rows,(0,W,0,W),[],[(1,0,1)],(1,1))==(2*W,(W,W),1)
    atomic(args.out,dict(route="exact_value_witness_and_ties_from_given_plan",cases=1900,
        counts=dict(counts),wide_bound_digits=len(str(W)),wide_corner_certified=True))
if __name__=="__main__":
    main()
