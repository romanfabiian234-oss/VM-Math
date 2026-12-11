"""Proof-carrying local numerical approximation without confusing it for an exact root."""
import argparse
from fractions import Fraction as F
from random import Random
from pathlib import Path
from collections import Counter
from experiment_queue import atomic

def f(x,a,b):return x**7-a*x**6+b*x-2
def box():
    l=F(19,20);r=F(21,20);amin=F(99,100);amax=F(104,100);bmin=F(196,100);bmax=F(208,100)
    assert f(l,amin,bmax)<0<f(r,amax,bmin)
    assert 7*l-6*amax>0
    return l,r,amin,amax,bmin,bmax
def approximation(a,b):
    l,r,amin,amax,bmin,bmax=box()
    assert amin<=a<=amax and bmin<=b<=bmax
    x=1+((a-1)-(b-2))/3;assert l<x<r
    e=abs(f(x,a,b))/b # proven lower derivative ≥ b on the box
    A=max(l,x-e);B=min(r,x+e)
    assert A<=B and f(A,a,b)<=0<=f(B,a,b)
    return x,A,B,e
def bisection(a,b,l,r,n):
    assert f(l,a,b)<=0<=f(r,a,b)
    for z in range(n):
        m=(l+r)/2
        if f(m,a,b)<=0:l=m
        else:r=m
    return l,r
def fixed_round(A,B,n):
    # Return a decimal rounded with floor(z+1/2); leave ambiguous enclosures unrounded.
    k=10**n
    a=(A*k+F(1,2))//1;b=(B*k+F(1,2))//1
    return a if a==b else None
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    v=approximation(F(103,100),F(206,100));assert v[0]==F(99,100) and v[3]>0 and fixed_round(v[1],v[2],2)==99
    g=Random(607);C=Counter()
    for i in range(720):
        a=F(g.randint(990,1040),1000);b=F(g.randint(1960,2080),1000)
        x,A,B,e=approximation(a,b)
        L,R=bisection(a,b,*box()[:2],25)
        assert min(B,R)>=max(A,L)
        C['verified_approximations']+=1;C['certified_same_round_2_decimals']+=fixed_round(A,B,2) is not None
        C['sufficiently_narrow_for_4_decimals']+=fixed_round(A,B,4) is not None
    atomic(args.out,dict(route='certified_local_approx_not_exact_root',counts=C,
      proof='With exact rational a,b in the box, corner signs and a uniform strictly positive derivative prove one root in (0.95,1.05). Evaluate the first-order parameter approximation in the original polynomial, divide the signed/absolute residual by a derivative lower bound to get a certified root interval, and only round when the interval supports it. An independent exact bisection overlaps all certifying intervals. First-order requested answer and exact zero are different.'))
if __name__=='__main__':main()
