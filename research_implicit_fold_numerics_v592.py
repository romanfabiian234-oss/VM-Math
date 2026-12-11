"""Exact branch admissibility and stable approximate evaluation are separate goals."""
import argparse,math
from collections import Counter,defaultdict
from decimal import Decimal,localcontext
from fractions import Fraction as F
from pathlib import Path
from random import Random
from statistics import median
from experiment_queue import atomic
from research_quadratic_implicit_radius_v591 import discriminant,exact_radius

def d(x):return Decimal(x.numerator)/Decimal(x.denominator)
def float_root(a,b,c,x):
    r=math.sqrt(b*b-2*a*c*x);s=math.copysign(r,b)
    return (-b+s)/a,-2*c*x/(b+s),-c*x/b
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);A=p.parse_args()
    g=Random(592);C=Counter();P=defaultdict(lambda:defaultdict(list))
    with localcontext() as ctx:
        ctx.prec=100
        for i in range(800):
            a,b,c=[F(g.choice((-1,1))*g.randint(1,23),g.randint(1,19)) for j in range(3)]
            R=exact_radius(a,b,c)
            s=1 if a*c>0 else -1
            for k in (2,8,12,18,26):
                x=s*R*F(1,10**k)
                assert discriminant(a,b,c,x)>0
                y=-2*d(c)*d(x)/(d(b)+d(discriminant(a,b,c,x)).sqrt().copy_sign(d(b)))
                assert abs(d(a)*y*y/2+d(b)*y+d(c)*d(x))<Decimal('1e-90')
                z=float_root(*map(float,[a,b,c,x]))
                for name,w in zip(('direct','stable','linear'),z):
                    pe=float(abs(Decimal.from_float(w)-y)/abs(y))
                    P[k][name].append(pe)
                    C[name+'_false_zero']+=w==0
                C['near_origin_scopes']+=1
            for k in (8,15,18):
                # Round both to the same machine number on some roots; exact
                # negative discriminant remains outside the real branch.
                for sgn in (-1,1):
                    x=s*R*(1+sgn*F(1,10**k))
                    true=discriminant(a,b,c,x)
                    aa,bb,cc,xx=map(float,[a,b,c,x])
                    v=bb*bb-2*aa*cc*xx
                    assert (true>0)==(sgn<0)
                    C['near_boundary_scopes']+=1
                    if (true>=0)!=(v>=0):C['float_feasibility_disagrees_exact']+=1
    atomic(A.out,dict(route='implicit_numeric_target_and_domain',counts=C,
      median_relative_error={k:{t:median(w) for t,w in g.items()} for k,g in P.items()},
      proof='The selected branch through zero is (-b+sgn(b)sqrt(D))/a. Multiplying by the conjugate yields -2 c x /(b+sgn(b)sqrt(D)), avoiding near-origin cancellation. The linear expression -cx/b is a first-order approximation, not the equation solution. Near a fold use the exact discriminant; root stabilization alone cannot determine feasibility after catastrophic cancellation. Generated rational inputs and 100-digit decimal control, IEEE double measured separately.'))
if __name__=='__main__':main()
