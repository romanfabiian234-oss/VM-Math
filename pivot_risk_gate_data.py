"""Sealed new parent families for the first-column-only causal intervention."""
from fractions import Fraction as Q
from hashlib import sha256
from random import Random

from pivot_risk_data import _rank


FAMILIES=("cyclic_fractional","block_border","conservation","one_unrepresentable")


def fresh():
    results=[]
    for n in (4,5,6):
        for f in FAMILIES:
            name=f"single-gate-v1/{f}/{n}";r=Random(int.from_bytes(sha256(name.encode()).digest(),"big"))
            sol=[Q(r.randint(-3,4),r.choice((1,1,2))) for _ in range(n)]
            A=[[Q(0)]*n for j in range(n)]
            if f=="cyclic_fractional":
                for j in range(n):
                    a=r.randrange(23,70);q=r.choice((37,59,79,97,103))
                    A[j][j]=Q(a,q);A[j][(j+1)%n]=Q(r.randrange(3,22),r.choice((43,61,67,101)))
                    A[j][(j+2)%n]=-Q(r.randrange(1,12),r.choice((29,31,47)))
            elif f=="block_border":
                for j in range(n):
                    A[j][j]=Q(2+r.randrange(9));A[j][(j+2)%n]=Q(r.choice((-3,-1,1,3)))
                a=A[0].copy()
                for j in range(1,n):
                    h=Q(r.choice((-1,1))*(2**r.randrange(10,14)+r.randrange(1,65)),r.choice((5,7,11)))
                    A[j]=[v+h*w for v,w in zip(A[j],a)]
            elif f=="conservation":
                for j in range(n):
                    A[j][j]=Q(1+r.randrange(5));A[j][(j+1)%n]=-A[j][j]
                a=A[0].copy();A[-1]=[Q(4)*v for v in a]
            else:
                # Unit diagonal and bounded superdiagonal, but the implied
                # solution requires more than 24 bits in either row order.
                h=Q(512+n*31)
                for j in range(n):
                    A[j][j]=Q(1)
                    if j+1<n:A[j][j+1]=-h
                sol=[h**(n-j-1) for j in range(n)]
            aug=[tuple(a+[sum(v*q for v,q in zip(a,sol))]) for a in A]
            if f=="conservation" and n!=5:aug[-1]=(*aug[-1][:-1],aug[-1][-1]+Q(1,13))
            r.shuffle(aug);one=tuple(aug);two=tuple(aug[1:]+aug[:1])
            if two==one:raise ValueError("paired row-order duplicate")
            if any(max(abs(v.numerator).bit_length(),v.denominator.bit_length())>24 for row in one for v in row):
                raise ValueError("new parent exceeds input contract")
            rank=_rank(tuple(x[:-1] for x in one));full=_rank(one)
            status="none" if full>rank else "unique" if rank==n else "infinite"
            results.extend(((name,f,one,status),(name+"/perm",f,two,status)))
    return results
