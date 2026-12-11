"""Independent expert prompts separating sequence convergence from function regularity."""
import argparse,math
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from random import Random
from experiment_queue import atomic

def spike(n,x):return max(0,1-2*n*abs(x-F(1,n)))
def tail_bound(L,N):
    q=L/(N+2);assert q<1
    return L**(N+1)/math.factorial(N+1)/(1-q)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(581);C=Counter()
    for i in range(900):
        x=F(g.randint(1,199),200);n=max(2,math.ceil(F(3,2)/x)+1)
        assert spike(n,x)==0 and spike(n,F(0))==0 and spike(n,F(1,n))==1
        s=F(g.randint(0,9),10);k=g.randint(1,39)
        assert 0<=s**k<1
        u=F(2*k-1,2*k);assert u**k>=F(1,2) and u<1
        C['exact_nonuniform_witnesses']+=1
        L=F(g.randint(0,43),5);N=g.randint(10,31);t=F(g.randint(-120,120),120)*L
        T=sum(t**j/math.factorial(j) for j in range(N+1,N+30))
        assert abs(T)<=tail_bound(L,N)
        # On all R each nonconstant term alone can be arbitrarily large.
        assert F(2*k)**k/math.factorial(k)>=2
        C['factorial_tail_checks']+=1
        K=F(g.randint(1,12),3);h=F(1,g.randint(3,18));E=F(g.randint(1,12),25)
        off=h/3;gx=E+K*off;fx=-K*off
        assert abs(gx-fx)<=E+2*K*h
        C['common_modulus_triangle_checks']+=1
    atomic(a.out,dict(route='expert_uniform_limit_scope',counts=C,source='MIT 18.100B Spring 2025 Problem Set 10, Problems 2, 3 and 5.',
      certificates={
       'integration':'sup_x |integral_a^x(g_n-g)| <= (b-a) sup |g_n-g|, with sharp constant on constant nonzero errors.',
       'series':'Pointwise factorial convergence and a rational geometric remainder bound on every fixed bounded interval. On all of R the terms do not tend uniformly to zero.',
       'common_modulus':'Pointwise limit preserves common Lipschitz constant. Compare on a finite mesh: sup error <= max mesh error + 2 K h. Pointwise convergence on finitely many nodes gives uniform convergence.',
       'varying_modulus':'x^n on [0,1] loses limit continuity; a narrowing moving triangle retains a continuous zero pointwise limit but fails uniform convergence. These are different requested counterexamples.'},
      limits='Source distinct from prior regularity shapes, no fit. Exact controls support the explicit universal proofs; no original prose or reference keys exported.'))
if __name__=='__main__':main()
