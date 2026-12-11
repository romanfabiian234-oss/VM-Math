"""Guard noninjective squaring and preserve original rational domains."""
import argparse
import itertools
import random
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
from experiment_queue import atomic


def rational_sqrt(x):
    if x<0:
        return None
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    return F(a,b) if (a*a,b*b)==(x.numerator,x.denominator) else None


def typed_sign(x,quad,den,lin,pole):
    # Original equation sqrt(lin(x)^2 + quad(x)/den(x)) = lin(x).
    q=den[0]*x+den[1]
    y=lin[0]*x+lin[1]
    p=(quad[0]*x+quad[1])*x+quad[2]
    return x!=pole and q!=0 and y>=0 and p==0


def direct(x,quad,den,lin,pole):
    if x==pole:
        return False
    try:
        base=(den[0]*x+den[1])
        y=lin[0]*x+lin[1]
        z=y*y+sum(c*x**u for u,c in enumerate(reversed(quad)))/base
        v=rational_sqrt(z)
        return v is not None and v==y
    except ZeroDivisionError:
        return False


def roots(a,b,c):
    d=b*b-4*a*c
    x=rational_sqrt(F(d))
    assert x is not None
    return {(-b+x)/(2*a),(-b-x)/(2*a)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(670)
    cases=wrong=empty=changes=verified_values=0
    missing=dict(original_pole=0,negative_rhs=0,denominator=0)
    grid=[F(a,b) for a in range(-4,5) for b in (1,2)]
    for _ in range(1950):
        u,v=[rng.choice(grid) for _ in range(2)]
        # (den_u*x-num_u)(den_v*x-num_v)
        quad=(u.denominator*v.denominator,-u.denominator*v.numerator-v.denominator*u.numerator,
               u.numerator*v.numerator)
        assert roots(*quad)=={u,v}
        den_root=rng.choice(grid+[u,v])
        den=(den_root.denominator,-den_root.numerator)
        lin=(rng.randint(-3,3),rng.randint(-3,3))
        pole=rng.choice(grid+[u,v,None])
        typed={x for x in roots(*quad) if typed_sign(x,quad,den,lin,pole)}
        sample=set(rng.sample(grid,6))|{u,v}
        expected={x for x in sample if direct(x,quad,den,lin,pole)}
        assert typed==expected
        for x in {u,v}:
            missing['original_pole']+=x==pole
            missing['negative_rhs']+=lin[0]*x+lin[1]<0
            missing['denominator']+=x==den_root
        inverted=(-lin[0],-lin[1])
        flipped={x for x in {u,v} if typed_sign(x,quad,den,inverted,pole)}
        assert flipped=={x for x in sample if direct(x,quad,den,inverted,pole)}
        changes+=typed!=flipped
        verified_values+=2*len(sample)
        wrong+=typed!={u,v}
        empty+=not typed
        cases+=1
    atomic(a.out,dict(route='squaring_preserve_original_domains',cases=cases,exact_direct_checks=verified_values,
       unguarded_changes_solution_set=wrong,empty_solution_sets=empty,principal_rhs_flip_changes=changes,
       overlapping_rejection_counts=missing))


if __name__=='__main__':
    main()
