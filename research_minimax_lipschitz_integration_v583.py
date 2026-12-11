"""Minimax finite sampling on the Lipschitz class; optimal sites and adversarial proof."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_lipschitz_integral_envelope_v582 import sweep
from research_finite_lipschitz_envelopes_v579 import check

def width(P,K,a,b):
    z,x=P[0];w,y=P[-1]
    v=K*((z-a)**2+(b-w)**2)/2
    for (t,u),(s,d) in zip(P,P[1:]):
        h=s-t
        v+=(K*h*h-(d-u)**2/K)/4 if K else 0
    return v
def midpoint_sites(a,b,n):return [a+(b-a)*F(2*k+1,2*n) for k in range(n)]
def endpoint_sites(a,b,n):return [a+(b-a)*F(k,n-1) for k in range(n)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
    g=Random(583);C=Counter()
    for i in range(560):
        a=F(g.randint(-15,4),5);b=a+F(g.randint(1,30),7);K=F(g.randrange(20),4);n=g.randint(2,20)
        X=[a+(b-a)*F(t,100) for t in sorted(g.sample(range(101),n))]
        P=[];v=F(g.randrange(-10,11))
        for x in X:
            if P:v+=K*(x-P[-1][0])*F(g.randrange(-5,6),5)
            P.append((x,v))
        assert check(P,K)
        hi=sweep(P,K,a,b)[0];lo=-sweep([(x,-d) for x,d in P],K,a,b)[0]
        assert (hi-lo)/2==width(P,K,a,b)
        Z=[(x,F(0)) for x in X]
        worst=width(Z,K,a,b)
        assert (hi-lo)/2<=worst and worst>=K*(b-a)**2/(4*n)
        for domain,sites,r in [('midpoints',midpoint_sites,n),('endpoints',endpoint_sites,n-1)]:
            pos=[(x,F(0)) for x in sites(a,b,n)];exact=K*(b-a)**2/(4*r)
            assert width(pos,K,a,b)==exact==sweep(pos,K,a,b)[0]
            C['optimal_layout_checks']+=1
        C['verified_data_conditioned_widths']+=1
    atomic(q.out,dict(route='lipschitz_minimax_integration_sampling',counts=C,
      theorem='On an interval of length L with known K, n exact samples optimally placed at equal-cell midpoints guarantee minimax absolute error K L²/(4n), or K L²/(4(n-1)) if endpoints must both be sampled. Interior gap contribution to zero-response radius is K h²/4; end contributions are K h²/2. Cauchy-Schwarz with doubled end gaps proves optimal site placement. On any deterministic adaptive policy an all-zero oracle fixes its path; two opposite Lipschitz distance-to-sample functions then force the same bound. Narrower data-conditioned ranges are possible; no stochastic-noise or randomized minimax claim.'))
if __name__=='__main__':main()
