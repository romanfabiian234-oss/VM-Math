"""Exact count laws for three fixed-size mechanisms with equal inclusion."""
import argparse
import itertools
import random
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import comb
from pathlib import Path
from experiment_queue import atomic
from research_sampling_moment_bounds_v667 import bounds


def srs(n,m,k):
    return {x:F(comb(m,x)*comb(n-m,k-x),comb(n,k))
            for x in range(max(0,k-n+m),min(k,m)+1)}


def circular(raw,k):
    n=len(raw)
    x=sum(raw[:k]); freq=Counter()
    for i in range(n):
        freq[x]+=1
        x+=raw[(i+k)%n]-raw[i]
    return {x:F(w,n) for x,w in freq.items()}


def stratified(raw,s,take):
    law={0:F(1)}
    for i in range(0,len(raw),s):
        new=defaultdict(F)
        for x,p in law.items():
            for y,q in srs(s,sum(raw[i:i+s]),take).items():
                new[x+y]+=p*q
        law=dict(new)
    return law


def norm(freq):
    n=sum(freq.values())
    return {x:F(v,n) for x,v in freq.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(668)
    diff_law=diff_variance=diff_tail=0
    for _ in range(640):
        s=rng.randint(2,4);g=rng.randint(2,3);take=rng.randrange(1,s)
        n=s*g;k=take*g
        r=[rng.randrange(2) for _ in range(n)]
        single=srs(n,sum(r),k)
        cy=circular(r,k);st=stratified(r,s,take)
        srs_brute=norm(Counter(sum(r[i] for i in idx) for idx in itertools.combinations(range(n),k)))
        cyc_brute=norm(Counter(sum((r+r)[i:i+k]) for i in range(n)))
        blocks=[list(itertools.combinations(range(i,i+s),take)) for i in range(0,n,s)]
        str_brute=norm(Counter(sum(r[i] for block in choice for i in block)
                               for choice in itertools.product(*blocks)))
        assert (single,cy,st)==(srs_brute,cyc_brute,str_brute)
        mu=F(k*sum(r),n)
        threshold=rng.randint(0,k+1)
        variance_bound, tail_bound=bounds(n,sum(r),k,threshold)
        pairs=[]
        for d in (single,cy,st):
            assert sum(d.values())==1 and sum(x*p for x,p in d.items())==mu
            var=sum((x-mu)**2*p for x,p in d.items())
            tail=sum(p for x,p in d.items() if x>=threshold)
            assert variance_bound[0]<=var<=variance_bound[1] and tail_bound[0]<=tail<=tail_bound[1]
            pairs.append((var,tail))
        diff_law+=any(single!=x for x in (cy,st))
        diff_variance+=len({x[0] for x in pairs})>1
        diff_tail+=len({x[1] for x in pairs})>1
    sample=[1,1,1,1,0,0,0,0]
    laws=[srs(8,4,4),circular(sample,4),stratified(sample,2,1)]
    tails=[sum(p for i,p in d.items() if i>=3) for d in laws]
    assert tails==[F(17,70),F(3,8),F(0)]
    atomic(a.out,dict(route='design_changes_joint_law',inventory_checks=640,
        direct_law_comparisons=1920,different_laws=diff_law,different_variance=diff_variance,
        different_sampled_tail=diff_tail,fixture_tail_srs_circular_stratified=list(map(str,tails))))


if __name__=='__main__':
    main()
