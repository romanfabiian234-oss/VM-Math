"""Domain-sensitive exact proof controls from independent analysis texts."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
import argparse
from sympy import symbols,pi,sin,cos,simplify
from experiment_queue import atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    n=symbols('n',integer=True,positive=True)
    assert simplify(sin((4*n+1)*pi/2)-sin((4*n+3)*pi/2))==2
    assert simplify(cos(2*pi*n**2))==1
    # Removing a positive lower cutoff produces genuine arbitrary-radius witnesses.
    g=Random(568);o=Counter()
    for i in range(1200):
        h=F(g.randint(1,500),g.randint(1,1000));a0=F(g.randint(1,26),g.randint(1,25))
        Y=a0+F(g.randint(0,400),g.randint(1,50));X=Y+h
        assert abs(1/X**2-1/Y**2)<=2*h/a0**3
        assert abs(1/X-1/Y)<=h/a0**2
        s=min(h/2,F(1,4));assert 0<s<2*s<1 and s<h and 1/s**2-1/(2*s)**2>=1
        k=max(2,h.denominator//h.numerator+2)
        assert F(1,k)<h and F(3,2)-F(1,k)>=1
        # x=2πk², y=x+1/k; Taylor gives 1-cos(1/k)≥1/(4k²).
        u=F(1,k);assert u*u/2-u**4/24>=u*u/4
        assert F(4,3*(4*k+1)*(4*k+3))<h # π>3, gives upper bound on inverse-phase distance
        # Disjoint closed integer-spaced roots and a second set at vanishing gap.
        off=F(1,k+2);assert 0<off<min(F(1,3),h)
        assert F(1,2)>off and 1-off>F(1,2) # no other indices in a relevant neighborhood
        o['rational_controls']+=1
    atomic(a.out,dict(route='expert_uniform_continuity_hypothesis_transfer',checks=o,
        sources={'Zakon':'§4.8 exercises 14(a–d), 16, 17','Lebl':'Basic Analysis §3.4 exercises 3.4.3–8'},
        implications=[
         '1/x² on x≥a>0: Lipschitz bound 2/a³; unboundedly steep near zero.',
         'sin(1/x) on x≥a>0: Lipschitz bound 1/a²; exact opposite phases arbitrarily close at zero.',
         'x cos(x) on a fixed bounded interval: derivative modulus ≤1+max|x|; on an unbounded positive ray, phases 2πk² and 2πk²+1/k separate outputs by at least 1 for k≥2.',
         'Disjoint closed sets individually allow constant functions, but a vanishing gap at infinity can give a continuous nonuniform function on their union. Positive separation (or disjoint compact sets) is a meaningful hypothesis.',
         'For bounded continuous f on (0,1), multiplication by x(1−x) extends continuously by zero at both endpoints; without boundedness it need not.'],
        limits='Analytic arguments are separate from exact rational and symbolic checks. Only mathematical source facts/references and authored contrasts, no model training.'))
if __name__=='__main__':main()
