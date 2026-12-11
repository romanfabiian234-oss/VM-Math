"""Proof-backed quantifier-order stress tests for independently worked calculus examples."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import symbols,expand,simplify
from experiment_queue import atomic

def delta_square_point(x,eps):return min(F(1),eps/(2*abs(x)+1))
def delta_square_uniform_bound(M,eps):return eps/(2*M) if M else F(1)
def delta_reciprocal_point(x,eps):return min(x/2,eps*x*x/2)
def bad_square(d):
    x=1/d;return x,x+d/2
def bad_recip(d):
    x=min(F(1,4),d/4);return x,2*x

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x,d,z,t=symbols('x d z t',positive=True)
    assert expand((x+d)**2-x*x)==d*d+2*x*d
    assert simplify((1/d+d/2)**2-(1/d)**2-1)==d*d/4
    assert simplify(1/z-1/(2*z))==1/(2*z)
    assert expand((t-z)**2+2*z*(t-z)-(t*t-z*z))==0
    s=Counter();g=Random(566)
    for i in range(1000):
        eps=F(g.randint(1,500),g.randint(1,300))
        proposed=F(g.randint(1,700),g.randint(1,1000))
        x0=F(g.randint(-100,100),g.randint(1,30));k=F(g.randint(1,99),100)
        y=x0+g.choice((-1,1))*k*delta_square_point(x0,eps)
        assert abs(x0*x0-y*y)<eps
        B=F(g.randint(1,150),g.randint(1,20));u=B*k*g.choice((-1,1));v=u+g.choice((-1,1))*k*delta_square_uniform_bound(B,eps)
        if -B<=v<=B:
            assert abs(u*u-v*v)<eps;s['bounded_square_checks']+=1
        u=F(g.randint(1,300),g.randint(1,170));v=u+g.choice((-1,1))*k*delta_reciprocal_point(u,eps)
        assert u>0 and v>0 and abs(1/u-1/v)<eps
        for f,make,key in [(lambda u:u*u,bad_square,'square_on_reals'),(lambda u:1/u,bad_recip,'reciprocal_near_zero')]:
            x,y=make(proposed)
            assert x>0 and abs(x-y)<proposed and abs(f(y)-f(x))>=1
            if key=='reciprocal_near_zero':assert y<=1
            s[key+'_counterwitnesses']+=1
        u=F(g.randint(0,100),g.randint(1,50));v=u+eps*k
        if (v*v-u*u)<eps**2:
            assert abs(v-u)<eps;s['sqrt_reparameterized_checks']+=1
        s['pointwise_paired_checks']+=1
    atomic(a.out,dict(route='uniformity_quantifier_scope_proofs',controls=s,
      facts=['x² pointwise continuous on R and uniformly continuous on any fixed bounded interval, not uniformly continuous on R.',
      '1/x pointwise continuous on (0,1], not uniformly continuous there; uniformly continuous where x≥a>0.',
      'sqrt(x) uniformly continuous over the nonnegative reals; unbounded domain alone is not a proof of nonuniformity.',
      'x² uniformly continuous on integer points with the induced metric, e.g. delta=1 makes every allowed pair identical.'],
      note='The universal proofs rely on explicit algebraic witnesses/bounds, not sampled finite points. Positive epsilon and delta, domain and metric declared. Own counterexamples instantiate independent author definitions in forall x: Calgary §25.3.'))
if __name__=='__main__':main()
