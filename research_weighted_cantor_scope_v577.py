"""Singular monotone counterexample: bounded variation is not absolute continuity."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def partition(r,p,n):
    out=[(F(0),F(1),F(1))]
    for _ in range(n):
        temp=[]
        for a,b,m in out:
            d=r*(b-a);temp.extend(((a,a+d,p*m),(b-d,b,(1-p)*m)))
        out=temp
    return out
def holder_at(r,p,e):
    assert 0<r<F(1,2) and 0<p<1 and 0<e<=1
    return max(p,1-p)**e.denominator<=r**e.numerator
def main():
    z=argparse.ArgumentParser();z.add_argument('--threads',type=int,required=True);z.add_argument('--out',type=Path,required=True);a=z.parse_args()
    assert holder_at(F(1,4),F(1,2),F(1,2)) and not holder_at(F(1,4),F(1,2),F(2,3))
    assert holder_at(F(1,3),F(1,2),F(3,5)) and not holder_at(F(1,3),F(1,2),F(2,3))
    R=Random(577);C=Counter()
    for i in range(160):
        r=F(R.randint(1,6),R.randint(13,20));p=F(R.randint(1,15),16)
        n=R.randint(1,7);P=partition(r,p,n);w=r**n;m=max(p,1-p)
        assert sum(b-a for a,b,k in P)==(2*r)**n
        assert sum(k for a,b,k in P)==1 and max(k for a,b,k in P)==m**n
        assert all(P[j][1]<P[j+1][0] for j in range(len(P)-1))
        for j in range(40):
            x=R.choice(P)[0]+w*F(R.randint(-10,10),13)
            assert sum(a<x+w and b>x for a,b,k in P)<=2
            C['intersection_controls']+=1
        C['profiles']+=1
    atomic(a.out,dict(route='weighted_cantor_regularities',controls=C,
      proof='Disjoint level-n cylinders cover length (2r)^n but carry mass 1, so no absolute continuity despite monotone variation 1, continuity and no atoms. If r^(n+1)<h≤r^n, an interval of length h meets at most two level-n cylinders, so its distribution increment is at most 2 max(p,1−p)^n. Repeating the heavier branch attains those masses on lengths r^n, proving sharp exponent log(max(p,1−p))/log(r). Rational exponent comparisons are exact by integer powers.',
      sources='The ordinary Cantor function is an independent example from Zakon §9.2 and MIT 18.100B The Devil’s Staircase. General affine ratios and weights are separately stated proof controls; no fit.'))
if __name__=='__main__':main()
