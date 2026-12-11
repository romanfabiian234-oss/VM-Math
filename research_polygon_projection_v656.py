"""Exact distinct-coordinate projection counts in a lattice-constrained polygon."""
import argparse
import itertools
import math
import random
import statistics
import time
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_bounds_v631 import floor_sum
from research_congruence_polygon_v634 import difference,restrict
from research_congruence_polygon_hull_v635 import envelope,fast_count


def project(lattice,xlo,xhi,lower,upper):
    """Count feasible points and distinct first coordinates with no materialization."""
    if not lower or not upper or any(d<=0 for a,b,d in lower+upper):
        raise ValueError("must provide finite lower/upper affine envelopes")
    if lattice is None:
        return 0,0
    r,p,s,k,q=lattice
    lo=(xlo-r+p-1)//p
    hi=(xhi-r)//p
    if lo>hi:
        return 0,0
    lb=envelope([(a*p,a*r+b,d) for a,b,d in lower],lo,hi,True)
    ub=envelope([(a*p,a*r+b,d) for a,b,d in upper],lo,hi,False)
    i=j=points=projected=0
    while i<len(lb) and j<len(ub):
        L,H,bot=lb[i]
        A,B,top=ub[j]
        lo,hi=max(L,A),min(H,B)
        i+=H<=B
        j+=B<=H
        a,b,d=top
        A,B,D=bot
        V,W=difference(top,bot) # numerator of actual vertical width over d*D
        lo,hi=restrict(lo,hi,V,W)
        if hi<lo:
            continue
        def count(t0,t1):
            if t1<t0:
                return 0
            n=t1-t0+1
            return (n+floor_sum(n,d*q,a-d*k,(a-d*k)*t0+b-d*s)
                     +floor_sum(n,D*q,D*k-A,(D*k-A)*t0+D*s-B))
        points+=count(lo,hi)
        narrow=restrict(lo,hi,-V,d*D*q-W-1) # width<q, at most one per column.
        wide=restrict(lo,hi,V,W-d*D*q)      # width>=q, at least one per column.
        projected+=count(*narrow)+max(0,wide[1]-wide[0]+1)
    assert 0<=projected<=points
    return points,projected


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(821652)
    distinct=zero=0
    for _ in range(2400):
        x0,x1=sorted(rng.sample(range(-12,13),2))
        Y=24
        bot=[(0,-Y,1)]
        top=[(0,Y,1)]
        for v in (bot,top):
            v.extend((rng.randint(-9,9),rng.randint(-18,18),rng.randint(1,8))
                     for _ in range(rng.randrange(4)))
        rows=[(rng.randint(-8,8),rng.randint(-8,8),rng.randint(-12,12),rng.randint(1,17))
              for _ in range(rng.randrange(4))]
        L=intersect(rows)
        pts=[(x,y) for x,y in itertools.product(range(x0,x1+1),range(-Y,Y+1))
             if all(d*y>=c*x+b for c,b,d in bot) and all(d*y<=c*x+b for c,b,d in top)
             and all((c*x+d*y-b)%m==0 for c,d,b,m in rows)]
        v,w=project(L,x0,x1,bot,top)
        assert (v,w)==(len(pts),len({x for x,y in pts}))
        assert v==fast_count(L,x0,x1,bot,top)[0]
        distinct+=v!=w
        zero+=v==0
    # Sloping envelope narrow before a crossing, wide after it, on a slanted congruence.
    n=300_000
    q=25_007
    rows=[(8191,-1,11,q)]
    L=intersect(rows)
    bot=[(-1,15_000,8),(0,-10_000,1)]
    top=[(3,9_000,7),(0,55_000,1)]
    before=[]
    after=[]
    for i in range(7):
        u=time.process_time_ns()
        P=X=0
        for x in range(n):
            l=max(-((-a*x-b)//d) for a,b,d in bot)
            h=min((a*x+b)//d for a,b,d in top)
            start=l+(8191*x-11-l)%q
            k=max(0,(h-start)//q+1)
            P+=k
            X+=k>0
        v=time.process_time_ns()
        ans=project(L,0,n-1,bot,top)
        w=time.process_time_ns()
        assert ans==(P,X)
        before.append(v-u)
        after.append(w-v)
    # Width q at exact equality: cannot classify such columns as 'at most one'.
    assert project(intersect([(0,1,0,7)]),0,4,[(0,0,1)],[(0,7,1)])==(10,5)
    atomic(a.out,dict(route="distinct_coordinate_projection_contract_exact",cases=2400,
        ordered_pairs_differ=distinct,empty_cases=zero,paired_columns=n,points=P,distinct_first=X,
        column_baseline_process_ns_median=statistics.median(before),
        envelope_process_ns_median=statistics.median(after)))
if __name__=="__main__":
    main()
