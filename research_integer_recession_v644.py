"""Exact unbounded 2-D lattice optimization via an orthant bounded core."""
import argparse
import collections
import itertools
import math
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_exact_input_v639 import solve


def geometry(rows):
    vertices=set()
    for (a,b,c),(d,e,f) in itertools.combinations(rows,2):
        det=a*e-d*b
        if det:
            x,y=Fraction(c*e-f*b,det),Fraction(a*f-d*c,det)
            if all(a*x+b*y<=c for a,b,c in rows):
                vertices.add((x,y))
    rays=set()
    for a,b,c in rows:
        g=math.gcd(a,b)
        if g:
            for dx,dy in ((b//g,-a//g),(-b//g,a//g)):
                if all(a*dx+b*dy<=0 for a,b,c in rows):
                    rays.add((dx,dy))
    # In a pointed planar cone there are at most two oriented extreme rays.
    assert len(rays)<=2
    return sorted(vertices),sorted(rays)


def preserving_ray(ray,congs):
    x,y=ray
    m=math.lcm(*(m//math.gcd(a*x+b*y,m) for a,b,c,m in congs))
    return m*x,m*y


def core(vertices,rays):
    out=[]
    for j in (0,1):
        lower=math.ceil(min(v[j] for v in vertices)+sum(min(0,d[j]) for d in rays))
        upper=math.floor(max(v[j] for v in vertices)+sum(max(0,d[j]) for d in rays))
        out.extend((lower,upper))
    return tuple(out)


def solve_open(congs,halfspaces,obj):
    """Closed rational polyhedron with integer objective; no implicit box."""
    a,b=obj
    found=[]
    for s,t in itertools.product((-1,1),repeat=2):
        hs=[*halfspaces,(-s,0,0),(0,-t,0)]
        vertices,rays=geometry(hs)
        if not vertices:
            continue
        rays=[preserving_ray(d,congs) for d in rays]
        box=core(vertices,rays)
        got=solve(congs,box,[(*row,'<=') for row in hs],obj,'max')
        if got is None:
            continue
        value,witness,n=got
        for dx,dy in rays:
            if a*dx+b*dy>0:
                return ("unbounded",witness,(dx,dy))
        has_zero_ray=any(a*dx+b*dy==0 for dx,dy in rays)
        found.append((value,witness,has_zero_ray))
    if not found:
        return ("infeasible",)
    best=max(x[0] for x in found)
    return ("finite",best,min(w for v,w,z in found if v==best),
            any(z for v,w,z in found if v==best))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(239644)
    stats=collections.Counter()
    # Independent whole finite box brute force; algorithm receives only its halfspaces.
    for _ in range(1050):
        x0,x1=sorted(rng.sample(range(-8,9),2))
        y0,y1=sorted(rng.sample(range(-8,9),2))
        hs=[(-1,0,-x0),(1,0,x1),(0,-1,-y0),(0,1,y1)]
        hs.extend((rng.randint(-8,8),rng.randint(-8,8),rng.randint(-16,16)) for _ in range(rng.randrange(3)))
        congs=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-19,19),rng.randint(1,12))
            for _ in range(rng.randrange(4))]
        a,b=rng.sample(range(-8,9),2)
        pts=[(x,y) for x,y in itertools.product(range(x0,x1+1),range(y0,y1+1))
             if all(A*x+B*y<=C for A,B,C in hs) and all((A*x+B*y-C)%M==0 for A,B,C,M in congs)]
        got=solve_open(congs,hs,(a,b))
        if pts:
            value=max(a*x+b*y for x,y in pts)
            assert got==("finite",value,min((x,y) for x,y in pts if a*x+b*y==value),False)
        else:
            assert got==("infeasible",)
        stats["bounded_"+got[0]]+=1
    # A rational strip can fail before any improving direction is relevant.
    for m in range(3,61):
        for shifted in (False,True):
            hs=[(m,0,1),(-m,0,1),(-1,-1,0)]
            congs=[(1,0,int(shifted),m),(0,1,2,m)]
            got=solve_open(congs,hs,(0,1))
            if shifted:
                assert got==("infeasible",)
            else:
                assert got[0]=="unbounded"
                x,y=got[1]
                dx,dy=got[2]
                assert x==0 and y>=0 and y%m==2 and dx==0 and dy>0 and dy%m==0
            stats["strip_"+got[0]]+=1
            got=solve_open(congs,hs,(0,-1))
            assert got==(("infeasible",) if shifted else ("finite",-2,(0,2),False))
    # Lines are not silently treated as pointed; orthants split them safely.
    got=solve_open([(1,0,1,7)],[(1,-1,0),(-1,1,0)],(1,-1))
    assert got[0]=="finite" and got[1]==0 and got[3]
    z=solve_open([],[(0,-1,-1)],(0,-1))
    assert z[0]=="finite" and z[1]==-1 and z[3]
    assert solve_open([],[(2,0,1),(-2,0,-1)],(0,1))==("infeasible",)
    atomic(args.out,dict(route="exact_recession_and_bounded_core_not_language",counts=dict(stats),
                         orthant_lineality_checked=True,nonempty_rational_no_integer_case=True))
if __name__=="__main__":
    main()
