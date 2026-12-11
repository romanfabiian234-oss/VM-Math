"""Normalize closed/strict rational constraints without changing integer semantics."""
import argparse
import collections
import itertools
import math
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_opt_v637 import optimize
from research_congruence_polygon_v634 import restrict


def plan(box, halfspaces):
    """(A,B,C,sense) over rational values: Ax+By [sense] C."""
    xlo,xhi,ylo,yhi=box
    lower=[]
    upper=[]
    for a,b,c,sense in halfspaces:
        a,b,c=map(Fraction,(a,b,c))
        d=math.lcm(a.denominator,b.denominator,c.denominator)
        a,b,c=(int(i*d) for i in (a,b,c))
        if sense not in ('<','<=','>','>=','='):
            raise ValueError(sense)
        if sense in ('<','<='):
            rows=[(a,b,c-int(sense=='<'))]
        elif sense in ('>','>='):
            rows=[(-a,-b,-c-int(sense=='>'))]
        else:
            rows=[(a,b,c),(-a,-b,-c)]
        for A,B,C in rows:
            if B>0:
                upper.append((-A,C,B))
            elif B<0:
                lower.append((A,-C,-B))
            else:
                xlo,xhi=restrict(xlo,xhi,-A,C)
    return (xlo,xhi,ylo,yhi),lower,upper


def solve(rows,box,halfspaces,obj,direction):
    if direction not in ('max','min'):
        raise ValueError(direction)
    a,b=map(Fraction,obj)
    d=math.lcm(a.denominator,b.denominator)
    s=1 if direction=='max' else -1
    src,lo,hi=plan(box,halfspaces)
    val=optimize(rows,src,lo,hi,(int(s*a*d),int(s*b*d)))
    return None if val is None else (Fraction(s*val[0],d),val[1],val[2])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(191397)
    stats=collections.Counter()
    for _ in range(1250):
        box=(-5,7,-8,8)
        direction=rng.choice(['max','min'])
        obj=[Fraction(rng.randrange(-7,8),rng.randint(1,5)) for _ in range(2)]
        hs=[(*[Fraction(rng.randrange(-12,13),rng.randint(1,5)) for _ in range(3)],
             rng.choice(['<','<=','>','>=','='])) for i in range(rng.randrange(5))]
        a,b=obj
        got=solve([],box,hs,obj,direction)
        real=[]
        closed=[]
        for x,y in itertools.product(range(-5,8),range(-8,9)):
            good=True
            weak=True
            for A,B,C,op in hs:
                D=A*x+B*y
                exact={'<':D<C,'<=':D<=C,'>':D>C,'>=':D>=C,'=':D==C}
                good &= exact[op]
                weak &= exact[{'<':'<=','>':'>='}.get(op,op)]
            if good: real.append((a*x+b*y,x,y))
            if weak: closed.append((a*x+b*y,x,y))
        extremum=(max if direction=='max' else min)
        if real:
            value=extremum(v for v,x,y in real)
            opts=[(x,y) for v,x,y in real if v==value]
            assert got==(value,min(opts),len(opts))
        else:
            assert got is None
        change=(None if not real else extremum(v for v,x,y in real))!=(None if not closed else extremum(v for v,x,y in closed))
        stats["weaken_strict_changes_value_or_feasibility"]+=change
        stats["changed_legal_set"]+=len(real)!=len(closed)
    big=10**25
    for shift in [Fraction(1,10**32),Fraction(-1,10**32)]:
        result=solve([], (big-2,big+2,0,0),[(1,0,big+shift,'<')],(1,0),'max')
        assert result[0]==big-(shift<0)
        assert float(big+shift)==float(big)
    atomic(args.out,dict(route="exact_strict_rational_plan_normalization_not_language",
        checked=1250,scope_counterfactuals=dict(stats),adjacent_integer_25_digit_targets_distinguished=True))
if __name__=="__main__":
    main()
