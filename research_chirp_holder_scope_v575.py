"""Sharp Hölder exponent for oscillation with vanishing amplitude."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
import mpmath as mp
from sympy import symbols,pi,sin,simplify
from experiment_queue import atomic

def exponent(alpha,beta):return min(F(1),alpha/(beta+1))
def proof_conditions(alpha,beta,gamma):
    assert alpha>0 and beta>0 and 0<gamma<=1
    # A pair of opposite phase points yields asymptotic ratio n^p.
    return alpha/(beta+1)>=gamma,(gamma*(beta+1)-alpha)/beta

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    n=symbols('n',integer=True,positive=True)
    assert simplify(sin(pi/2+2*pi*n))==1 and simplify(sin(3*pi/2+2*pi*n))==-1
    mp.mp.dps=70;g=Random(575);C=Counter()
    for i in range(600):
        A=F(g.randint(1,10),g.randint(1,5));B=F(g.randint(1,9),g.randint(1,4))
        G=exponent(A,B)
        assert proof_conditions(A,B,G)[0]
        if G<1:
            G2=(G+1)/2
            assert proof_conditions(A,B,G2)==(False,(G2*(B+1)-A)/B) and proof_conditions(A,B,G2)[1]>0
            C['nonlipschitz_profiles']+=1
        am=mp.mpf(A.numerator)/A.denominator;bm=mp.mpf(B.numerator)/B.denominator
        gm=mp.mpf(G.numerator)/G.denominator
        # Computational stress only; the universal upper/lower proof is below.
        x=mp.mpf(g.randint(1,800))/1000
        y=g.choice((mp.mpf('0'),x/2,x-mp.mpf(10)**(-g.randint(4,12))))
        V=lambda t: t**am*mp.sin(t**(-bm)) if t else mp.mpf('0')
        h=abs(x-y)
        assert abs(V(x)-V(y))<=(2**(am+1)+am+bm)*h**gm
        j=g.randint(1,600);u=(mp.pi/2+2*mp.pi*j)**(-1/bm);v=(3*mp.pi/2+2*mp.pi*j)**(-1/bm)
        assert abs(V(u)-V(v)-(u**am+v**am))<mp.mpf('1e-57')
        C['numerical_stress_pairs']+=1
    atomic(a.out,dict(route='sharp_holder_exponent_oscillatory_power',counts=C,
       rule='For alpha,beta>0, x^alpha sin(x^-beta) extended by zero at x=0 on [0,1] is Hölder of sharp exponent min(1,alpha/(beta+1)), with 1 denoting Lipschitz.',
       upper_proof='If smaller point y ≤ h^(1/(beta+1)), both x,y ≤2h^(1/(beta+1)); bound amplitudes. Otherwise the derivative bound (alpha+beta)y^(alpha-beta-1) yields the same exponent when alpha<beta+1. If alpha≥beta+1 the derivative is bounded outright.',
       sharp_proof='Take reciprocal-power points at phases pi/2+2pi*n and 3pi/2+2pi*n. The value separation is order n^(-alpha/beta) and input spacing is O(n^(-1-1/beta)) by the mean value theorem on the inverse phase map. The Hölder quotient diverges for every larger exponent up to one.',
       sources='MIT 18.100A Assignment 13 (2012) and Lebl Basic Analysis §3.4 use special oscillatory examples; sharp parametric result is a scoped proof extension. Numerical checks are not the proof.'))
if __name__=='__main__':main()
