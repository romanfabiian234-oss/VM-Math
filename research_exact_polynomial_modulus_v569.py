"""Rational Lipschitz certificates for polynomials, with independent root isolation."""
import argparse,heapq,itertools
from collections import Counter
from fractions import Fraction as F
from math import comb
from pathlib import Path
from random import Random
from statistics import median
from time import process_time_ns
from sympy import Poly,Rational,Symbol
from experiment_queue import atomic

def trim(a):
    b=list(map(F,a))
    while len(b)>1 and b[-1]==0:b.pop()
    return b or [F(0)]
def der(a):
    return trim([i*x for i,x in enumerate(a) if i])
def evalp(c,x):
    y=0
    for a in reversed(c):y=y*x+a
    return y
def bern(c,a,b):
    n=len(c)-1
    q=[sum(c[k]*comb(k,i)*a**(k-i)*(b-a)**i for k in range(i,n+1)) for i in range(n+1)]
    return tuple(sum(q[j]*F(comb(k,j),comb(n,j)) for j in range(k+1)) for k in range(n+1))
def split(C):
    if len(C)==1:return C,C
    a=[C[0]];b=[C[-1]]
    while len(C)>1:
        C=tuple((x+y)/2 for x,y in zip(C,C[1:]))
        a.append(C[0]);b.append(C[-1])
    return tuple(a),tuple(reversed(b))
def upper(C):return max(map(abs,C))

def bound(c,a,b,tol):
    assert a<b and tol>0
    B=bern(c,a,b)
    assert B[0]==evalp(c,a) and B[-1]==evalp(c,b)
    lo=max(abs(B[0]),abs(B[-1]));stack=[(-upper(B),0,a,b,B)]
    k=0;maxwidth=1
    while -stack[0][0]>lo+tol:
        _,_,l,u,V=heapq.heappop(stack)
        m=(l+u)/2
        A,C=split(V)
        assert A[-1]==C[0]==evalp(c,m)
        lo=max(lo,abs(A[-1]))
        k+=1
        heapq.heappush(stack,(-upper(A),2*k-1,l,m,A))
        heapq.heappush(stack,(-upper(C),2*k,m,u,C))
        maxwidth=max(maxwidth,len(stack))
        assert k<10000
    hi=-stack[0][0];assert hi>=lo and hi-lo<=tol
    return lo,hi,k,maxwidth

def interval_horner(c,a,b):
    lo=hi=F(0)
    for e in reversed(c):
        z=(a*lo,a*hi,b*lo,b*hi)
        lo,hi=min(z)+e,max(z)+e
    return lo,hi

def independent(c,a,b,tol):
    x=Symbol('x')
    dd=der(c)
    base=max(abs(evalp(c,a)),abs(evalp(c,b)))
    if dd==[0]:return base,base
    M=max(1,abs(a),abs(b))+1
    L=max(F(1),sum(abs(z)*M**j for j,z in enumerate(dd)))
    eps=tol/(L*40)
    p=Poly(sum(Rational(f)*x**j for j,f in enumerate(dd)),x,domain='QQ')
    I=p.intervals(eps=Rational(eps),inf=Rational(a),sup=Rational(b))
    lo=hi=base
    for (u,v),rep in I:
        an,bn=max(a,F(u)),min(b,F(v))
        assert an<=bn
        z=interval_horner(c,an,bn)
        hi=max(hi,max(map(abs,z)))
        lo=max(lo,abs(evalp(c,(an+bn)/2)))
    assert 0<=hi-lo<=tol
    return lo,hi

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    tol=F(1,4096);g=Random(569);C=Counter();bench={'bernstein':[],'root_isolation':[]};rat=[]
    for i in range(13):
        d=[F(0)]*i+[F(1)]
        z=der(d)
        q=bound(z,F(0),F(1),tol)
        assert q[:2]==(i,i)==independent(z,F(0),F(1),tol)
        C['human_power_family_specializations']+=1
    for j in range(420):
        n=g.randint(1,10)
        r=trim([F(g.randint(-10,10),g.randint(1,5)) for _ in range(n+1)])
        c=der(r)
        L=F(g.randint(-12,1),g.randint(4,11));R=L+F(g.randint(2,12),g.randint(4,11))
        if j%2:d={'bernstein':bound,'root_isolation':independent}
        else:d={'root_isolation':independent,'bernstein':bound}
        z={}
        for k,f in d.items():
            T=process_time_ns();z[k]=f(c,L,R,tol);bench[k].append((process_time_ns()-T)/1e6)
        a1,b1,s,w=z['bernstein'];a2,b2=z['root_isolation']
        assert max(a1,a2)<=min(b1,b2)
        U=sum(abs(q)*max(abs(L),abs(R))**i for i,q in enumerate(c))
        C['roots']+=1;C['subdivisions']+=s;C['strictly_tighter_than_absolute_coefficient_bound']+=b1<U
        if b1:rat.append(float(U/b1))
    atomic(a.out,dict(route='certified_lipschitz_constants_polynomial',controls=C,
       median_cpu_ms={k:round(median(v),6) for k,v in bench.items()},median_coefficient_bound_over_certificate=median(rat),
       proof='On a nondegenerate compact interval the least Lipschitz constant is max |p prime| by the mean value theorem and difference quotients. Exact rational Bernstein control polygons certify an upper bound, actual points certify a lower bound; all-points root isolation of the derivative of p prime independently brackets the same extrema. No neural training.'))
if __name__=='__main__':main()
