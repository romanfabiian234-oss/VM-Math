"""Exact nested-index proof receipts; checker does not use a modular inverse."""
import argparse
import collections
import math
import random
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect


def in_kernel(dx,dy,p,k,q):
    t,mod=divmod(dx,p)
    return mod==0 and (dy-k*t)%q==0


def verify(rows,steps):
    if len(rows)!=len(steps):
        return False
    parent=(0,1,0,0,1)
    for j,((a,b,c,m),child) in enumerate(zip(rows,steps)):
        if m<1:
            return False
        r,p,s,k,q=parent
        A=a*p+b*k
        B=b*q
        R=c-a*r-b*s
        d=math.gcd(A,B,m)
        if child is None:
            return j==len(rows)-1 and R%d!=0
        if R%d or len(child)!=5 or any(type(v) is not int for v in child):
            return False
        u,P,v,K,Q=child
        if not (0<=u<P and 0<=v<Q and 0<=K<Q):
            return False
        if P*Q*d!=p*q*m:
            return False
        if not in_kernel(u-r,v-s,p,k,q):
            return False
        if not in_kernel(P,K,p,k,q) or not in_kernel(0,Q,p,k,q):
            return False
        if (a*u+b*v-c)%m or (a*P+b*K)%m or b*Q%m:
            return False
        parent=child
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(734651)
    mutant=collections.Counter()
    genuine=contradictions=0
    for i in range(3600):
        n=rng.randint(1,14)
        x,y=rng.randint(-100,100),rng.randint(-100,100)
        rows=[]
        steps=[]
        for j in range(n):
            a,b,m=rng.randint(-100,100),rng.randint(-100,100),rng.randint(1,180)
            c=a*x+b*y if i%3 else rng.randint(-100,100)
            rows.append((a,b,c,m))
            steps.append(intersect(rows))
            if steps[-1] is None:
                break
        assert verify(rows,steps)
        genuine+=1
        contradictions+=steps[-1] is None
        for j,s in enumerate(steps):
            if s is None:
                assert not verify(rows,steps[:j]+[steps[j-1] if j else (0,1,0,0,1)])
                mutant["replace_contradiction_by_affine"]+=1
                continue
            assert not verify(rows,steps[:j]+[None]+steps[j+1:])
            mutant["fabricated_contradiction"]+=1
            for field in (1,4):
                w=list(s)
                w[field]*=2
                # Strict sublattice may satisfy originals everywhere but must not pass as complete.
                if field==1:
                    w[3]=(2*w[3])%w[4]
                assert not verify(rows,steps[:j]+[w]+steps[j+1:])
                mutant["omit_valid_points"]+=1
            w=list(s)
            w[0]+=w[1]
            assert not verify(rows,steps[:j]+[w]+steps[j+1:])
            mutant["noncanonical"]+=1
            for field in (0,2,3):
                mod=w[1] if field==0 else w[4]
                if mod<2:
                    continue
                z=list(s)
                z[field]=(z[field]+1)%mod
                assert not verify(rows,steps[:j]+[z]+steps[j+1:])
                mutant["wrong_scope_or_coset"]+=1
    # Infeasible prefix is enough to certify an arbitrary longer list (submit the prefix).
    assert verify([(0,0,1,4)],[None])
    assert not verify([(0,0,0,4)],[None])
    atomic(args.out,dict(route="checked_completeness_receipts_not_language",
        independent_check="nested inclusion and equal finite index, plus divisibility contradictions",
        valid_verified=genuine,infeasible_verified=contradictions,
        rejected_mutants=dict(mutant),mutants_total=sum(mutant.values())))
if __name__=="__main__":
    main()
