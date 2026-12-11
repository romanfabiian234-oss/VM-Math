"""Compressed exact bounded objective-level fibers, separate from optimum search."""
import argparse
import itertools
import math
import random
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_polygon_v634 import restrict
from research_congruence_opt_v637 import optimize


def nonconstant_fiber(rows,box,lower,upper,a,b,value):
    if a==b==0:
        raise ValueError("constant objective needs two-dimensional representation")
    base=intersect(rows)
    if base is None:
        return None
    r,p,s,k,q=base
    A=a*p+b*k
    B=b*q
    R=value-a*r-b*s
    g=math.gcd(A,B)
    if R%g:
        return None
    if B:
        w=abs(B)//g
        t=pow(A//g,-1,w)*(R//g)%w if w>1 else 0
        u=(R-A*t)//B
        dt=B//g
        du=-A//g
    else:
        t,u,dt,du=R//A,0,0,1
    x,y=r+p*t,s+k*t+q*u
    dx,dy=p*dt,k*dt+q*du
    if (dx,dy)<(0,0):
        dx,dy=-dx,-dy
    assert dx or dy
    xlo,xhi,ylo,yhi=box
    if dx:
        lo,hi=(xlo-x+dx-1)//dx,(xhi-x)//dx
    else:
        lo,hi=(ylo-y+dy-1)//dy,(yhi-y)//dy
    for C,D in [(dx,x-xlo),(-dx,xhi-x),(dy,y-ylo),(-dy,yhi-y)]:
        lo,hi=restrict(lo,hi,C,D)
    for c,d,e in lower:
        lo,hi=restrict(lo,hi,e*dy-c*dx,e*y-c*x-d)
    for c,d,e in upper:
        lo,hi=restrict(lo,hi,c*dx-e*dy,c*x+d-e*y)
    if hi<lo:
        return None
    return (x+dx*lo,y+dy*lo),(dx,dy),hi-lo+1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    r=random.Random(697632)
    full=empty=opt_matches=levels=0
    for i in range(2200):
        box=tuple(sorted(r.sample(range(-12,13),2)))+tuple(sorted(r.sample(range(-12,13),2)))
        x0,x1,y0,y1=box
        rows=[(r.randrange(-12,13),r.randrange(-12,13),r.randrange(-17,18),r.randrange(1,13))
              for j in range(r.randrange(4))]
        low=[(r.randrange(-4,5),r.randrange(-14,15),r.randrange(1,7)) for j in range(r.randrange(3))]
        up=[(r.randrange(-4,5),r.randrange(-14,15),r.randrange(1,7)) for j in range(r.randrange(3))]
        a,b=r.choice([(1,0),(0,1),(-2,0),(0,-4),(4,6),(3,-5),(9,3),(-8,-3)])
        ref=[(x,y) for x,y in itertools.product(range(x0,x1+1),range(y0,y1+1))
             if all(e*y>=c*x+d for c,d,e in low) and all(e*y<=c*x+d for c,d,e in up)
             and all((c*x+d*y-e)%m==0 for c,d,e,m in rows)]
        vmax=max((a*x+b*y for x,y in ref), default=0)
        for level in {vmax,vmax-1,vmax+1,r.randrange(-31,32)}:
            expected=[(x,y) for x,y in ref if a*x+b*y==level]
            got=nonconstant_fiber(rows,box,low,up,a,b,level)
            levels+=1
            if not got:
                assert not expected
                empty+=1
                continue
            (x,y),(dx,dy),n=got
            assert [(x+dx*j,y+dy*j) for j in range(n)]==expected
            full+=1
            if level==vmax:
                assert optimize(rows,box,low,up,(a,b))==(vmax,(x,y),n)
                opt_matches+=1
    W=10**24
    rows=[(1,0,0,7)]
    box=(0,W,0,W)
    # All y=W-x, x divisible by 7.
    assert nonconstant_fiber(rows,box,[],[],1,1,W)==((0,W),(7,-7),W//7+1)
    assert nonconstant_fiber(rows,box,[],[],14,14,14*W)==((0,W),(7,-7),W//7+1)
    assert nonconstant_fiber(rows,box,[],[],14,14,14*W+1) is None
    atomic(args.out,dict(route="compact_complete_objective_fibers_not_language",levels=levels,
        nonempty_levels=full,empty_levels=empty,optimum_independently_crosschecked=opt_matches,
        huge_tie_count_digits=len(str(W//7+1))))
if __name__=="__main__":
    main()
