"""Rank, count and bounded projection for a certified affine congruence lattice."""
import argparse
import collections
import itertools
import random
import statistics
import time
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect


def floor_sum(n,m,a,b):
    """Sum floor((a*i+b)/m) for i in [0,n), signed a,b and positive m."""
    ans=0
    while True:
        qa,a=divmod(a,m)
        qb,b=divmod(b,m)
        ans+=n*(n-1)//2*qa+n*qb
        top=a*n+b
        if top<m:
            return ans
        n,b=divmod(top,m)
        a,m=m,a


def count(lattice,box):
    if lattice is None:
        return 0,0
    r,p,s,k,q=lattice
    xlo,xhi,ylo,yhi=box
    m=(xlo-r+p-1)//p
    n=(xhi-r)//p-m+1
    if n<=0 or ylo>yhi:
        return 0,0
    b=-s-k*m
    pair=floor_sum(n,q,-k,yhi+b)-floor_sum(n,q,-k,ylo-1+b)
    xcount=pair if yhi-ylo+1<q else n
    return pair,xcount


def select(lattice,box,index):
    """Zero-based lexicographic ordered-pair rank."""
    if index<0 or index>=count(lattice,box)[0]:
        return None
    r,p,s,k,q=lattice
    xlo,xhi,ylo,yhi=box
    lo=(xlo-r+p-1)//p
    hi=(xhi-r)//p
    while lo<hi:
        mid=(lo+hi)//2
        if count(lattice,(xlo,r+p*mid,ylo,yhi))[0]>index:
            hi=mid
        else:
            lo=mid+1
    x=r+p*lo
    before=count(lattice,(xlo,x-1,ylo,yhi))[0]
    y0=s+k*lo
    y=ylo+(y0-ylo)%q+q*(index-before)
    assert ylo<=y<=yhi
    return x,y


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(68731)
    delta=collections.Counter()
    for _ in range(2500):
        xlo,xhi=sorted(rng.sample(range(-22,23),2))
        ylo,yhi=sorted(rng.sample(range(-22,23),2))
        box=(xlo,xhi,ylo,yhi)
        x0,y0=rng.randint(-10,10),rng.randint(-10,10)
        known=rng.randrange(2)
        rows=[]
        for j in range(rng.randrange(0,6)):
            a,b,m=rng.randint(-10,10),rng.randint(-10,10),rng.randint(1,14)
            rows.append((a,b,a*x0+b*y0 if known else rng.randint(-10,10),m))
        exact=[(x,y) for x,y in itertools.product(range(xlo,xhi+1),range(ylo,yhi+1))
               if all((a*x+b*y-c)%m==0 for a,b,c,m in rows)]
        lattice=intersect(rows)
        swapped=intersect([(b,a,c,m) for a,b,c,m in rows])
        a=count(lattice,box)
        b=count(swapped,(ylo,yhi,xlo,xhi))
        assert a==(len(exact),len({x for x,y in exact}))
        assert b==(len(exact),len({y for x,y in exact}))
        for j in {-1,0,len(exact)//2,len(exact)-1,len(exact)}:
            assert select(lattice,box,j)==(exact[j] if 0<=j<len(exact) else None)
        delta["pairs_vs_x"]+=a[0]!=a[1]
        delta["x_vs_y"]+=a[1]!=b[1]
        delta["globally_feasible_box_empty"]+=lattice is not None and not exact
    modest_n=360_000
    q=94_129
    rows=[(54_717,-1,29,q)]  # y = 54717*x-29 (mod q)
    lattice=intersect(rows)
    box=(0,modest_n-1,-10_000,21_358)
    simple_times=[]
    fast_times=[]
    for i in range(7):
        start=time.process_time_ns()
        simple=sum(box[2]+((54_717*x-29-box[2])%q)<=box[3] for x in range(modest_n))
        mid=time.process_time_ns()
        got=count(lattice,box)
        end=time.process_time_ns()
        assert got==(simple,simple)
        simple_times.append(mid-start)
        fast_times.append(end-mid)
    extreme=(0,10**18,-10**8,10**8)
    extreme_count=count(lattice,extreme)[0]
    d=select(lattice,extreme,extreme_count//2)
    assert d is not None
    x,y=d
    assert (54_717*x-y-29)%q==0
    assert count(lattice,(0,x-1,extreme[2],extreme[3]))[0]+(y-(extreme[2]+(y-extreme[2])%q))//q==extreme_count//2
    atomic(args.out,dict(route="bounded_count_and_rank_exact_not_language",independently_checked=2500,
        differential=dict(delta),bounded_columns=modest_n,paired_repeats=7,
        exact_count=simple,scan_process_ns_median=statistics.median(simple_times),
        floor_sum_process_ns_median=statistics.median(fast_times),
        extreme_columns=10**18+1,extreme_rank_roundtrip=True))
if __name__=="__main__":
    main()
