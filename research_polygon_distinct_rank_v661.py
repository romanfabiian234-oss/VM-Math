"""Rank/select over distinct attainable integer quantities and certify a witness."""
import argparse
import collections
import itertools
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_exact_input_v639 import plan
from research_polygon_linear_observable_v658 import transformed,xgcd
from research_polygon_projection_v656 import project


def route(rows,box,hs,coeff,ranks):
    if coeff==(0,0):
        raise ValueError("constant quantity uses a separate route")
    rs,bs,ds,g=transformed(rows,box,hs,coeff)
    (lo,hi,yl,yh),lower,upper=plan(bs,[(*d,'<=') for d in ds])
    lower=[(0,yl,1),*lower]
    upper=[(0,yh,1),*upper]
    L=intersect(rs)
    def prefix(x):
        return project(L,lo,x,lower,upper)[1]
    count=prefix(hi)
    results=[]
    aa,bb=coeff
    g,s,t=xgcd(aa,bb)
    A,B,C,D=aa//g,bb//g,-t,s
    for k in ranks:
        if k<0 or k>=count:
            results.append(None)
            continue
        ql,qh=lo,hi
        while ql<qh:
            m=(ql+qh)//2
            if prefix(m)>k:
                qh=m
            else:
                ql=m+1
        u=ql
        assert prefix(u)==k+1 and prefix(u-1)==k
        r,p,y,sh,q=L
        idx,rem=divmod(u-r,p)
        assert rem==0
        lb=max(-((-a*u-b)//d) for a,b,d in lower)
        ub=min((a*u+b)//d for a,b,d in upper)
        v=lb+(y+sh*idx-lb)%q
        assert lb<=v<=ub
        x,yy=D*u-B*v,-C*u+A*v
        assert aa*x+bb*yy==g*u
        results.append((g*u,(x,yy)))
    return count,results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(656661)
    checks=collections.Counter()
    for i in range(1500):
        W=rng.randint(3,13)
        H=rng.randint(3,13)
        rows=[(rng.randint(-7,7),rng.randint(-7,7),rng.randint(-9,9),rng.randint(1,9)) for _ in range(rng.randrange(3))]
        hs=[(rng.randint(-7,7),rng.randint(-7,7),Fraction(rng.randint(-21,40),rng.randint(1,5))) for _ in range(rng.randrange(3))]
        a0,b0=rng.sample(range(-9,10),2)
        box=(-W,W,-H,H)
        points={(x,y) for x,y in itertools.product(range(-W,W+1),range(-H,H+1))
            if all((a*x+b*y-c)%m==0 for a,b,c,m in rows) and all(a*x+b*y<=c for a,b,c in hs)}
        vals=sorted({a0*x+b0*y for x,y in points})
        req=[-1,0,len(vals)//2,len(vals)-1,len(vals)]
        n,got=route(rows,box,hs,(a0,b0),req)
        assert n==len(vals)
        for i,ans in zip(req,got):
            if i<0 or i>=len(vals):
                assert ans is None
            else:
                target,(x,y)=ans
                assert target==vals[i] and (x,y) in points and target==a0*x+b0*y
                checks["correct_returned_witnesses"]+=1
            checks["requests"]+=1
    N=10**51
    box=(0,N,0,N)
    rows=[(1,1,3,19)]
    cap=N
    k=10**41
    n,r=route(rows,box,[(1,1,cap)],(2,2),[k,-1])
    assert n==(N-3)//19+1 and r[0][0]==2*(3+19*k) and r[1] is None
    atomic(a.out,dict(route="exact_ranking_distinct_possible_values",cases=1500,checks=dict(checks),
                       giant_rank_digits=len(str(k))))
if __name__=="__main__":
    main()
