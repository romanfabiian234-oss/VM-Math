"""Exact level fibers with missing/finite ends, separate from recession classifier."""
import argparse
import collections
import math
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_integer_recession_v644 import solve_open


def levels(congs,hs,obj,value):
    a,b=obj
    if a==b==0:
        raise ValueError("constant objective level can be two-dimensional")
    L=intersect(congs)
    if L is None:
        return None
    r,p,s,k,q=L
    A,B=a*p+b*k,b*q
    g=math.gcd(A,B)
    R=Fraction(value)-a*r-b*s
    if R.denominator!=1 or R.numerator%g:
        return None
    R=R.numerator
    if B:
        mod=abs(B)//g
        t=pow(A//g,-1,mod)*(R//g)%mod if mod>1 else 0
        u=(R-A*t)//B
        S,U=B//g,-A//g
    else:
        t,u=R//A,0
        S,U=0,1
    x,y=r+p*t,s+k*t+q*u
    dx,dy=p*S,k*S+q*U
    if (dx,dy)<(0,0):
        dx,dy=-dx,-dy
    lo=hi=None
    for c,d,z in hs:
        h=c*dx+d*dy
        rhs=Fraction(z)-c*x-d*y
        if h==0 and rhs<0:
            return None
        if h>0:
            top=math.floor(rhs/h)
            hi=top if hi is None else min(hi,top)
        if h<0:
            bot=math.ceil(rhs/h)
            lo=bot if lo is None else max(lo,bot)
    if lo is not None and hi is not None and lo>hi:
        return None
    return (x,y),(dx,dy),lo,hi


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(792146)
    stats=collections.Counter()
    for _ in range(1700):
        # x=c and y in one progression intersecting a signed optional interval.
        x=rng.randint(-29,29)
        u=rng.choice([None,Fraction(rng.randint(-43,25),2)])
        v=rng.choice([None,Fraction(rng.randint(-29,49),2)])
        m=rng.randint(1,17)
        res=rng.randrange(m)
        congr=[(0,1,res,m)]
        hs=[(0,-1,-u)] if u is not None else []
        if v is not None: hs.append((0,1,v))
        if rng.randrange(3)==0: hs.append((1,0,x-1))
        j0=math.ceil((u-res)/m) if u is not None else None
        j1=math.floor((v-res)/m) if v is not None else None
        got=levels(congr,hs,(1,0),x)
        impossible=len(hs)>int(u is not None)+int(v is not None)
        impossible=impossible or j0 is not None and j1 is not None and j0>j1
        if impossible:
            assert got is None
            stats["empty"]+=1
            continue
        assert got is not None
        (X,Y),(dx,dy),lo,hi=got
        assert X==x and (dx,dy)==(0,m)
        assert (None if lo is None else Y+lo*m)==(None if j0 is None else res+j0*m)
        assert (None if hi is None else Y+hi*m)==(None if j1 is None else res+j1*m)
        stats["finite_cardinality" if lo is not None and hi is not None else "infinite_cardinality"]+=1
        stats["no_lex_min"]+=lo is None
    for _ in range(1250):
        hs=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-40,40)) for i in range(rng.randrange(6))]
        congs=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-17,17),rng.randint(1,19)) for _ in range(rng.randrange(4))]
        obj=tuple(rng.sample(range(-8,9),2))
        o=solve_open(congs,hs,obj)
        if o[0]!="finite":
            continue
        ans=levels(congs,hs,obj,o[1])
        assert ans is not None
        (x,y),(dx,dy),lo,hi=ans
        assert (lo is None or hi is None)==o[3]
        assert levels(congs,hs,obj,o[1]+1) is None
        X,Y=o[2]
        k=(X-x)//dx if dx else (Y-y)//dy
        assert (x+dx*k,y+dy*k)==(X,Y)
        assert (lo is None or k>=lo) and (hi is None or k<=hi)
        if lo is not None and not o[3]:
            assert (x+dx*lo,y+dy*lo)==o[2]
        stats["matched_recession_optimal_faces"]+=1
    atomic(args.out,dict(route="complete_unbounded_level_scope_not_language",counts=dict(stats),
                         analytic_families=1700,random_general_candidates=1250))
if __name__=="__main__":
    main()
