"""Proof certificates for noisy interval anchors and unknown target values."""
import argparse,itertools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def sample_lower(P,K):
    # Exact linear majorant propagated in both directions.
    a=[l for x,l,u in P];b=a.copy()
    for i in range(1,len(P)):a[i]=max(a[i],a[i-1]-K*(P[i][0]-P[i-1][0]))
    for i in reversed(range(len(P)-1)):b[i]=max(b[i],b[i+1]-K*(P[i+1][0]-P[i][0]))
    return [max(i,j) for i,j in zip(a,b)]
def threshold(P):
    if any(l>u for x,l,u in P):return None
    z=F(0);w=None
    for (x,l,u),(y,v,k) in itertools.combinations(P,2):
        d=y-x;h=max(l-k,v-u)
        if d==0:
            if h>0:return None
            continue
        if h/d>z:z=h/d;w=(x,y,h)
    return z,w
def feasible(P,K):
    return all(z<=u for z,(_,l,u) in zip(sample_lower(P,K),P))
def upper_lower(P,K,t):
    return max(l-K*abs(x-t) for x,l,u in P),min(u+K*abs(x-t) for x,l,u in P)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    e=[(F(0),F(0),F(0)),(F(1),F(0),F(4)),(F(2),F(3),F(3))]
    assert all(feasible(e[i:i+2],F(1)) for i in (0,1))
    assert not feasible(e,F(1)) and threshold(e)==(F(3,2),(0,2,3))
    assert threshold([(F(1),F(0),F(0)),(F(1),F(1),F(1))]) is None
    R=Random(580);C=Counter()
    for i in range(800):
        n=R.randint(2,14);P=[]
        for x in sorted(R.sample(range(60),n)):
            l=F(R.randint(-30,50),R.randint(2,11));u=l+F(R.randrange(20),R.randint(2,11));P.append((F(x),l,u))
        r,w=threshold(P);assert feasible(P,r)
        if r:
            assert w[2]==r*(w[1]-w[0]) and not feasible(P,r-F(1,10000))
            C['sharp_infeasibility_witnesses']+=1
        assert sample_lower(P,r)==[max(l-r*abs(t-x) for x,l,u in P) for t,_,_ in P]
        t=F(R.randint(0,91),3);l,u=upper_lower(P,r,t)
        assert l<=u
        for v in (l,u,(l+u)/2):
            Q=sorted(P+[(t,v,v)])
            assert feasible(Q,r) and threshold(Q)[0]<=r
        assert not feasible(sorted(P+[(t,l-F(1,5),l-F(1,5))]),r)
        assert not feasible(sorted(P+[(t,u+F(1,5),u+F(1,5))]),r)
        C['anchor_sets']+=1;C['target_witnesses']+=3;C['out_of_interval_rejections']+=2
    atomic(a.out,dict(route='interval_anchor_lipschitz_ambiguity',controls=C,
      proof='Intervals are globally compatible iff all lower cones at every given anchor stay below its upper restriction. If true, the upper/lower Lipschitz envelopes are actual admissible extensions; adding any point within the range remains compatible. The exact minimum K is the maximal positive interval separation divided by distinct sample separation. Coincident disjoint intervals are a contradiction independent of K. Individual adjacent satisfiability is not enough with interval-valued anchors.'))
if __name__=='__main__':main()
