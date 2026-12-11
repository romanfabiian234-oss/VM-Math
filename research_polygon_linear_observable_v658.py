"""Exact distinct values of any integral linear quantity over a bounded lattice polygon."""
import argparse
import collections
import itertools
import math
import random
from pathlib import Path

from experiment_queue import atomic
from research_polygon_unordered_v657 import boxes_hs,count


def xgcd(a,b):
    if b==0:
        return abs(a),(1 if a>=0 else -1),0
    g,x,y=xgcd(b,a%b)
    return g,y,x-(a//b)*y


def transformed(rows,box,hs,coeff):
    a,b=coeff
    if a==b==0:
        raise ValueError("zero observable is separately trivial")
    g,s,t=xgcd(a,b)
    A,B=a//g,b//g
    C,D=-t,s
    assert A*D-B*C==1
    def form(x,y):
        return x*D-y*C,-x*B+y*A
    rs=[(*form(x,y),z,m) for x,y,z,m in rows]
    hs=[(*form(x,y),z) for x,y,z in [*hs,*boxes_hs(box)]]
    xl,xh,yl,yh=box
    corners=list(itertools.product((xl,xh),(yl,yh)))
    U=[A*x+B*y for x,y in corners]
    V=[C*x+D*y for x,y in corners]
    bounds=(min(U),max(U),min(V),max(V)) if xl<=xh and yl<=yh else (1,0,1,0)
    return rs,bounds,hs,g


def values(rows,box,hs,coeff):
    if coeff==(0,0):
        return int(bool(count(rows,box,hs)[0]))
    rs,bs,ds,g=transformed(rows,box,hs,coeff)
    return count(rs,bs,ds)[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(54658)
    stats=collections.Counter()
    for i in range(2050):
        X,Y=sorted(rng.sample(range(-10,11),2))
        U,V=sorted(rng.sample(range(-10,11),2))
        box=(X,Y,U,V)
        hs=[(rng.randint(-7,7),rng.randint(-7,7),rng.randint(-14,14))
            for _ in range(rng.randrange(4))]
        rows=[(rng.randint(-8,8),rng.randint(-8,8),rng.randint(-15,15),rng.randint(1,16))
              for _ in range(rng.randrange(4))]
        F=[(x,y) for x,y in itertools.product(range(X,Y+1),range(U,V+1))
            if all(a*x+b*y<=c for a,b,c in hs) and all((a*x+b*y-c)%m==0 for a,b,c,m in rows)]
        qty=[]
        for a0,b0 in ((1,1),(1,-1),(0,0),(rng.randint(-20,20),rng.randint(-20,20))):
            expected=len({a0*x+b0*y for x,y in F})
            assert values(rows,box,hs,(a0,b0))==expected
            qty.append(expected)
        stats["sum_and_difference_counts_differ"]+=qty[0]!=qty[1]
        stats["distinct_sum_differs_from_tuple_count"]+=qty[0]!=len(F)
        stats["nonempty"]+=bool(F)
    n=10**34
    box=(0,n,0,n)
    assert values([],box,[(1,1,n)],(1,1))==n+1
    assert values([],box,[(1,1,n)],(2,-2))==2*n+1
    assert values([(1,1,3,17)],box,[(1,1,n)],(-99,-99))==(n-3)//17+1
    atomic(a.out,dict(route="exact_distinct_linear_values_with_given_plan",cases=2050,
        independent_observables=8200,wide_arithmetic_checks=3,counters=dict(stats)))
if __name__=="__main__":
    main()
