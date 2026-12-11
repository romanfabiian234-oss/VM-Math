"""Conditioning and ambiguity of a closest point near a symmetry-breaking target."""
import argparse
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_parabola_global_nearest_v618 import certificate,normalized_derivative

def local_certificate(a,V,h):
    assert a>0 and h>0
    if V>0:
        u=h/V
        l=max(F(0),u-2*a*a*h**3/V**4)
        return 'linear_regime',(l,u)
    if V==0:
        return 'critical_cube_root',h/(2*a*a)
    return 'symmetry_broken',h/(-2*V)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    G=Random(619);C=Counter()
    for i in range(650):
        a=F(G.randint(1,20),G.randint(1,11));h=F(G.randint(1,6),10**G.randint(1,30))
        if i%3==0:
            V=F(G.randint(1,22),G.randint(1,15))
            kind,p=local_certificate(a,V,h);l,r=p
            f=lambda t:2*a*a*t**3+V*t-h
            assert f(l)<=0<=f(r)
        elif i%3==1:
            kind,p=local_certificate(a,F(0),h)
            assert 2*a*a*p==h and p>0
        else:
            rho=F(G.randint(1,22),G.randint(1,13))
            V=-2*a*a*rho*rho
            kind,p=local_certificate(a,V,h)
            k=(1-V)/(2*a)
            assert normalized_derivative(rho,a,F(0),h,k)==-h
            assert normalized_derivative(rho+p,a,F(0),h,k)>=0
            assert certificate(a,F(0),F(0),k)==('two_equal_global',rho*rho)
        C[kind]+=1
    atomic(args.out,dict(route='nearest_branch_sensitivity_premise',counts=C,
      proof='For h>0 write the stationary positive root as 2 a² t³+Vt=h, V=1+2a(b-k). If V>0, t lies below h/V with exact error at most 2a²h³/V⁴. If V=0, t grows as h^(1/3). If V<0, the positive solution starts at rho=sqrt(−V/(2a²)) and shifts at most h/(−2V), by the derivative bound on t≥rho. The negative perturbation selects the reflected point. At h=0 both roots tie when V<0, so an uncertain horizontal input covering both signs cannot identify a unique selected minimizer. Distance itself need not inherit the discontinuity of selecting one minimizer.'))
if __name__=='__main__':main()
