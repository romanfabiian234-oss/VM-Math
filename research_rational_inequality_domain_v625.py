"""Check exact strict rational inequalities without silently restoring holes."""
import argparse
from fractions import Fraction as F
from collections import Counter
from random import Random
from pathlib import Path
from sympy import Poly,Symbol,Rational
from experiment_queue import atomic
from research_polynomial_open_domain_guard_v624 import audit
X=Symbol('x')

def coeff(P):return [F(q) for q in reversed(P.all_coeffs())]
def atroots(P,a,b,ca,cb):
    if P.is_zero:return True
    return any(not (u==v and ((not ca and F(u)==a) or (not cb and F(v)==b)))
               for (u,v),m in P.intervals(inf=Rational(a),sup=Rational(b)))
def classify(P,Q,a,b,ca,cb,K,full):
    if Q.is_zero:return dict(status='empty_original_domain')
    if full and atroots(Q,a,b,ca,cb):return dict(status='not_defined_throughout_requested_domain')
    N=P-Rational(K)*Q
    pol=N*Q
    weak=audit(coeff(pol),a,b,ca,cb)[0]
    if N.is_zero:return dict(status='checked',weak=True,strict=False,equality_attained=True)
    G=N.gcd(Q)
    # Iterate because every multiplicity at each shared zero is outside the
    # original domain, not only min(multiplicities). Do not change the domain.
    while G.degree()>0:
        N=N.exquo(G);G=N.gcd(Q)
    equal=atroots(N,a,b,ca,cb)
    return dict(status='checked',weak=weak,strict=weak and not equal,equality_attained=equal)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a0=p.parse_args()
    g=Random(625);C=Counter()
    for j in range(475):
        a=F(-1);b=F(2);h=F(g.randint(-4,7),4);t=g.choice([h,F(-1),F(2),F(0),F(1,4)])
        K=F(g.randint(-21,22),5);ca,cb=g.choice((True,False)),g.choice((True,False))
        expr=lambda v:Poly(X-Rational(v),X,domain='QQ')
        Q=expr(h)**g.randint(1,4)
        sign=g.choice((-1,1));P=Q*(Rational(K)+sign*expr(t)**2)
        at=lambda z:(z>a or z==a and ca) and (z<b or z==b and cb)
        Z=classify(P,Q,a,b,ca,cb,K,False)
        eq=at(t) and h!=t
        assert Z==dict(status='checked',weak=sign>0,strict=sign>0 and not eq,equality_attained=eq)
        whole=classify(P,Q,a,b,ca,cb,K,True)
        assert (whole['status']=='not_defined_throughout_requested_domain')==at(h)
        C['removable_hole_profiles']+=1
        if at(h) and h==t and sign>0:
            assert Z['strict'];C['missing_equality_point_preserves_strictness']+=1
    atomic(a0.out,dict(route='exact_rational_inequality_domain_semantics',checks=C,
      proof='Before simplifying, establish whether the original denominator has a zero in the requested full interval. On the natural domain, sign(P/Q−K) equals sign((P−KQ)Q) away from holes; continuity of the product and density of the remaining points make closure-based weak verification sound. Find equality roots only after stripping every shared denominator root from the numerator, using gcd repeatedly without restoring any original excluded points. A hole can remove the only zero and preserve a strict inequality.'))
if __name__=='__main__':main()
