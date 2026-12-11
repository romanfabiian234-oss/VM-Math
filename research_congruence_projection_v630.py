"""Exact integer affine lattice for heterogeneous two-variable congruences."""
import argparse
import itertools
import math
import random
from pathlib import Path

from experiment_queue import atomic


def intersect(rows):
    # x=r+p*t, y=s+k*t+q*u; p,q positive and 0<=r<p, 0<=s,k<q.
    r,p,s,k,q=0,1,0,0,1
    for a,b,c,m in rows:
        if m < 1:
            raise ValueError("modulus must be positive")
        A=(a*p+b*k)%m
        B=(b*q)%m
        R=(c-a*r-b*s)%m
        g=math.gcd(B,m)
        d=math.gcd(A,g)
        if R%d:
            return None
        h=g//d
        t0=(R//d)*pow(A//d,-1,h)%h if h>1 else 0
        w=m//g
        inv=pow(B//g,-1,w) if w>1 else 0
        u0=inv*((R-A*t0)//g)%w
        j=inv*(-A*h//g)%w
        r,p,s,k,q=r+p*t0,p*h,s+k*t0+q*u0,k*h+q*j,q*w
        s,k=s%q,k%q
        assert 0<=r<p
    return r,p,s,k,q


def evaluate(lattice,L):
    if lattice is None:
        return set()
    r,p,s,k,q=lattice
    return {(x,y) for t,x in enumerate(range(r,L,p)) for y in range((s+k*t)%q,L,q)}


def direct(rows,L):
    return {(x,y) for x,y in itertools.product(range(L),repeat=2)
            if all((a*x+b*y-c)%m==0 for a,b,c,m in rows)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(918620)
    checked=compatible=asymmetric=coupled=ties=0
    for i in range(4200):
        M=rng.randint(1,28)
        divisors=[m for m in range(1,M+1) if M%m==0]
        x0,y0=rng.randrange(M),rng.randrange(M)
        rows=[]
        for _ in range(rng.randrange(0,8)):
            a,b,m=rng.randint(-33,33),rng.randint(-33,33),rng.choice(divisors)
            c=(a*x0+b*y0)%m if i%2 else rng.randint(-45,45)
            rows.append((a,b,c,m))
        L=math.lcm(*(m for a,b,c,m in rows))
        f=intersect(rows)
        y=intersect([(b,a,c,m) for a,b,c,m in rows])
        truth=direct(rows,L)
        assert evaluate(f,L)==truth
        assert {(b,a) for a,b in evaluate(y,L)}==truth
        assert all(intersect(rows[:j]) is not None for j in range(len(rows)+1)) if truth else f is None
        rng.shuffle(rows)
        assert intersect(rows)==f # canonical Hermite columns, independent of order
        checked+=1
        if f is not None:
            r,p,s,k,q=f
            assert L%p==L%q==(L//p*k)%q==0
            assert len(truth)==(L//p)*(L//q)
            assert {x for x,y0 in truth}==set(range(r,L,p))
            compatible+=1
            asymmetrical=len({x for x,y0 in truth})!=len({y0 for x,y0 in truth})
            asymmetric+=asymmetrical
            coupled+=k!=0
            ties+=len(truth)>1
    atomic(args.out,dict(route="supported_exact_lattice_execution_not_language",systems=checked,
                         feasible=compatible,infeasible=checked-compatible,
                         differing_projected_cardinality=asymmetric,nonzero_shear=coupled,
                         multiple_pair_solutions=ties,exact_matches=checked))
if __name__=="__main__":
    main()
