"""Sharp one-class count tail and variance under fixed-size equal inclusion."""
import argparse
import itertools
import random
from fractions import Fraction as F
from math import comb
from pathlib import Path
from experiment_queue import atomic


def bounds(n,m,k,t):
    lo,hi=max(0,k-(n-m)),min(m,k)
    mu=F(k*m,n)
    f=mu.numerator//mu.denominator
    variance=((mu-f)*(f+1-mu),(mu-lo)*(hi-mu))
    if t<=lo:
        p=(F(1),F(1))
    elif t>hi:
        p=(F(0),F(0))
    else:
        p=(max(F(0),(mu-t+1)/(hi-t+1)),min(F(1),(mu-lo)/(t-lo)))
    return variance,p


def oracle(n,m,k,mu):
    # Admissible rates from actually attainable counts in labeled samples.
    support=sorted({sum(x<m for x in s) for s in itertools.combinations(range(n),k)})
    for a in support:
        for b in support:
            if a<b and a<=mu<=b:
                p=(b-mu)/(b-a)
                yield {a:p,b:1-p}
        if a==mu:
            yield {a:F(1)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(667)
    ambiguity=variance_ambiguity=verified_vertices=0
    for _ in range(1200):
        n=rng.randrange(1,13);m=rng.randrange(n+1);k=rng.randrange(n+1);t=rng.randrange(-1,k+3)
        mu=F(k*m,n)
        tail=[];variance=[]
        for d in oracle(n,m,k,mu):
            assert sum(d.values())==1 and sum(x*p for x,p in d.items())==mu
            # Check per-group inclusion of the lifted histogram law.
            for group in (0,1):
                count=m if group==0 else n-m
                if not count:
                    continue
                actual=F(0)
                for x,p in d.items():
                    take=x if group==0 else k-x
                    if take:
                        actual+=p*F(comb(count-1,take-1),comb(count,take))
                assert actual==F(k,n)
            tail.append(sum(p for x,p in d.items() if x>=t))
            variance.append(sum((x-mu)**2*p for x,p in d.items()))
            verified_vertices+=1
        expected=((min(variance),max(variance)),(min(tail),max(tail)))
        assert bounds(n,m,k,t)==expected
        ambiguity+=min(tail)!=max(tail)
        variance_ambiguity+=min(variance)!=max(variance)
    v,p=bounds(8,4,4,3)
    atomic(a.out,dict(route='equal_inclusion_sharp_moments',checks=1200,
                      exact_extreme_laws_verified=verified_vertices,tail_not_identified=ambiguity,
                      variance_not_identified=variance_ambiguity,fixture=dict(n=8,m=4,k=4,t=3,
                      variance=list(map(str,v)),tail=list(map(str,p)))))


if __name__=='__main__':
    main()
