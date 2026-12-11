"""Sharp height and quantitative conditioning of the certified implicit branch."""
import argparse
from fractions import Fraction as F
from random import Random
from collections import Counter
from pathlib import Path
from experiment_queue import atomic
from research_global_sharp_ift_radius_v596 import maxgap,penalty

def maximum_gap_absent_fold(x,t):
    h=1-x*x;k=2*abs(t*x)
    assert 0<=k<h
    return -(h*h-k*k)/h
def jetgap(x,t,y,v):
    return x*x+y*y-(v-1)**2-penalty(x,(v+1)*y-2*t*x)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    random=Random(597);C=Counter()
    for i in range(1600):
        x=F(random.randint(1,999),1000);H=1-x*x
        t=H*F(random.randint(-999,999),2000)/x
        M=maximum_gap_absent_fold(x,t);assert M==maxgap(x,t)<0
        y=F(random.randint(-1000,1000),1000);v=-M*F(random.randint(0,99),400)
        assert jetgap(x,t,y,v)<=jetgap(x,t,y,0)+4*v<0
        # Rational slices in arbitrary driver dimension: choose a rational height
        # h with h(2−h)>s²+2t*s; signs alone bracket the single known branch.
        z=x*x+2*abs(t*x);h=1-(1-z)/3
        assert 0<h<1 and h*(2-h)>z
        C['exact_margin_and_height_checks']+=1
    atomic(a.out,dict(route='quantitative_conditioning_global_ift_branch',counts=C,
      proof='Under V596 normalize Hessian bound and vertical derivative to 1. With s=a||x||/b, t=c/b, and q=s²+2ts<1, Taylor yields the sharp height bound |f(x)|≤(b/a)(1−sqrt(1−q)), attained by the extremal quadratic along its worst ray. In each radial two-dimensional slice the maximal possible stationary-jet gap is −eta, eta=(1-s²)−(2 t s)²/(1-s²)>0. The minimized penalty is 2-Lipschitz in its absolute argument; replacing vertical derivative 0 by v>0 increases the gap by at most 4v for |y|≤1. Thus the actual vertical derivative is at least b eta/4 (not claimed sharp). All driver dimensions with one scalar dependent variable follow by restricting to each radial slice and applying the usual local implicit theorem. Multiple dependent outputs are not covered.'))
if __name__=='__main__':main()
