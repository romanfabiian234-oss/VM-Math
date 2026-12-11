"""Sharp implicit radius under a vertical convexity/concavity premise."""
import argparse
from collections import Counter
from fractions import Fraction as F
from random import Random
from pathlib import Path
from experiment_queue import atomic
from research_ift_radius_sandwich_v594 import obstruct

def bisect(fun,steps):
    a,b=F(-1),F(1);assert fun(a)<0<fun(b)
    for _ in range(steps):
        m=(a+b)/2
        if fun(m)>=0:b=m
        else:a=m
    return a,b

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);A=p.parse_args()
    rng=Random(595);C=Counter()
    for i in range(950):
        t=F(rng.randint(0,100),rng.randint(1,25))
        # Find samples arbitrarily inside the outer quadratic obstruction radius.
        a,b=F(0),F(2)
        for _ in range(16):
            s=(a+b)/2
            if obstruct(s,t):b=s
            else:a=s
        x=a*F(999,1000)*rng.choice((-1,1))
        assert x*x+2*t*abs(x)<1
        c=rng.choice((-1,1))*t;sgn=rng.choice((-1,1))
        d=F(rng.randint(-4,4),16);e=F(rng.randint(-4,4),16)
        v=F(rng.randint(5,8),16)*sgn;q=F(rng.randint(-3,3),128)
        # On |y|≤1 Hessian row sums <=1; F_yy keeps the sign of v.
        assert abs(d)+abs(e)<=1 and abs(e)+abs(v)+6*abs(q)<=1
        assert abs(v)>6*abs(q)
        f=lambda y:c*x+y+(d*x*x+2*e*x*y+v*y*y)/2+q*y**3
        l,r=bisect(f,32)
        if sgn>0:
            derivative_lower=f(l)/(l+1)-f(-1)/(l+1) if l>-1 else F(0)
            # At the root itself the convex secant from -1 is positive.
            uniform_lower=-f(-1)/2
        else:
            uniform_lower=f(1)/2
        assert uniform_lower>0
        for y in [l,r]:assert 1+e*x+v*y+3*q*y*y>0
        C['bisected_polynomial_scopes']+=1
    atomic(A.out,dict(route='sharp_vertical_convex_implicit_radius',checks=C,
      proof='With sign-fixed vertical curvature (convex or concave for each x), Taylor at y=±b/a gives strict opposite signs for |x|<(sqrt(c²+b²)−c)/a; all evaluations need the Hessian bound on the containing rectangle. Each convex vertical zero has positive derivative by its chord from the left negative endpoint, and each concave zero by its chord to the right positive endpoint. Convexity or concavity excludes a second zero with this sign pattern. Local C1 graphs glue. The concave extremal quadratic loses every root beyond the same radius, proving sharpness for the sign-fixed class. Arbitrary varying vertical curvature is not covered. Exact rational stress checks exercise the proof, not replace it.'))
if __name__=='__main__':main()
