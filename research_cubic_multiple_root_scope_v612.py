"""Independent human problem: smooth local branch versus global coefficient ambiguity."""
import argparse,itertools
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from random import Random
from sympy import symbols,Matrix,expand,diff,simplify,discriminant
from experiment_queue import atomic

def outcomes(a,b):
    q=a*a-3*b
    # Report the set as a center and radius-square to avoid approximate equality.
    z=-2*a**3/27+a*b/3
    if q<0:return 'no_real_multiple_root',None
    if q==0:return 'triple_only',(z,0)
    return 'two_distinct_double_root_constants',(z,4*q**3/729)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    x,r,s,A,B,C=symbols('x r s A B C',real=True)
    V=expand((x-r)**2*(x-s));T=[-(2*r+s),r*r+2*r*s,-r*r*s]
    assert expand(V-(x**3+T[0]*x*x+T[1]*x+T[2]))==0
    assert simplify(Matrix(T[:2]).jacobian([r,s]).det()-2*(s-r))==0
    D=discriminant(x**3+A*x*x+B*x+C,x)
    assert simplify(D.subs(dict(zip([A,B,C],T))))==0
    assert simplify(diff(D,C).subs(dict(zip([A,B,C],T)))-4*(s-r)**3)==0
    for w in (r,s):
        assert simplify(diff(T[2],w)+r*r*diff(T[0],w)+r*diff(T[1],w))==0
    G=Random(609);O=Counter()
    for i in range(1000):
        a,b=[F(G.randrange(-15,16),G.randint(1,8)) for _ in (r,s)]
        status,v=outcomes(a,b);q=a*a-3*b
        if q==0:assert (a,b,v[0])==(a,a*a/3,a**3/27)
        if q>0:
            center,re=v
            # Pull back the quadratic discriminant as a function of C.
            d= D.subs({A:a,B:b})
            assert simplify(d.subs(C,center)-27*re)==0
            assert simplify(diff(d,C).subs(C,center))==0 and re>0
        O[status]+=1
    atomic(args.out,dict(route='cubic_discriminant_local_global_scope',counts=O,
      proof='A double root r and simple root s yield coefficients a=−(2r+s), b=r²+2rs, c=−r²s. The (a,b) projection has determinant 2(s−r), hence the local c(a,b) graph exactly off the triple-root set. Differentiating the factored constraint yields dc=−r² da−r db. Globally at a²−3b>0, two choices of c share (a,b); at equality only the triple-root value; below there is no real multiple root. At every triple-root point, nearby double-root configurations produce two distinct nearby c values and defeat a local full graph.',
      source='Waterloo MATH247, Exercises for Chapter 5, 5(b), independent instructor. Algebraic source task; no fit.'))
if __name__=='__main__':main()
