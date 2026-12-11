"""Independent analytic lower-dimensional and unbounded lattice oracle."""
import argparse
import collections
import math
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_integer_recession_v644 import solve_open


def axis(lo,hi,res,m,o):
    """Analytic feasibility and optimum for interval intersect one class."""
    bot=math.ceil(lo) if lo is not None else None
    top=math.floor(hi) if hi is not None else None
    start=bot+(res-bot)%m if bot is not None else None
    end=top-(top-res)%m if top is not None else None
    if start is not None and end is not None and start>end:
        return "empty",None,False
    if o>0 and end is None or o<0 and start is None:
        return "unbounded",None,False
    if not o:
        return "finite",0,(start is None or end is None)
    return "finite",o*(end if o>0 else start),False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(5487645)
    stats=collections.Counter()
    for i in range(1890):
        p,q=rng.randint(-12,12),rng.randint(-12,12)
        U=(1,p,q,1+p*q)  # determinant one, integer variables biject.
        ox,oy=rng.randint(-13,13),rng.randint(-13,13)
        if i%41==0: ox+=10**18
        a,b=rng.randint(-8,8),rng.randint(-8,8)
        if i%5==0: a=0
        if i%7==0: b=0
        A,B,C,D=U
        obj=(a*A+b*C,a*B+b*D) # objective offset tracked separately
        hs=[]
        congs=[]
        expected=[]
        for P,Q,H,o in [(A,B,ox,a),(C,D,oy,b)]:
            lo=rng.choice([None,Fraction(rng.randint(-22,15),rng.randint(1,5))])
            hi=rng.choice([None,Fraction(rng.randint(-13,23),rng.randint(1,5))])
            mod=rng.randint(1,13)
            res=rng.randrange(mod)
            if lo is not None: hs.append((-P,-Q,H-lo))
            if hi is not None: hs.append((P,Q,hi-H))
            congs.append((P,Q,res-H,mod))
            expected.append(axis(lo,hi,res,mod,o))
        cats=[x[0] for x in expected]
        target="infeasible" if "empty" in cats else "unbounded" if "unbounded" in cats else "finite"
        result=solve_open(congs,hs,obj)
        assert result[0]==target
        stats[target]+=1
        if target=="infeasible":
            continue
        x,y=result[1] if target=="unbounded" else result[2]
        assert all(A*x+B*y<=C for A,B,C in hs)
        assert all((A*x+B*y-C)%m==0 for A,B,C,m in congs)
        if target=="unbounded":
            dx,dy=result[2]
            assert all(A*dx+B*dy<=0 for A,B,C in hs)
            assert all((A*dx+B*dy)%m==0 for A,B,C,m in congs)
            assert obj[0]*dx+obj[1]*dy>0
        else:
            value=expected[0][1]+expected[1][1]-a*ox-b*oy
            assert result[1]==value==obj[0]*x+obj[1]*y
            infinite=expected[0][2] or expected[1][2]
            assert result[3]==infinite
            stats["finite_with_infinitely_many_optimizers"]+=infinite
    # Optimize y on an unbounded x-line: a witness exists, but no lexicographic first.
    v=solve_open([],[(0,1,0),(0,-1,0)],(0,1))
    assert v[0]=="finite" and v[1]==0 and v[3]
    atomic(args.out,dict(route="analytic_unbounded_lattice_scope_crosscheck_not_language",
                         cases=1890,counts=dict(stats),no_global_lex_min_for_unbounded_tie_line=True))
if __name__=="__main__":
    main()
