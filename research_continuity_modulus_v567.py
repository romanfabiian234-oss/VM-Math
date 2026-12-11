"""Exact finite-radius guarantees with separate input/output strictness."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def square(M,h,strict_input,open_domain):
    cap=min(M,h)
    return cap*(2*M-cap),not open_domain and (not strict_input or M<h)
def reciprocal(a,width,h,strict_input,open_top):
    cap=h if width is None else min(width,h)
    return cap/(a*(a+cap)),(not strict_input or cap<h) and (not open_top or width is None or cap<width)
def guarantee(sup,attained,e,strict_output):
    return sup<e or sup==e and (not strict_output or not attained)
def candidates(case,A,W,h,strict,opened):
    # If maximum is excluded, shorten separation and/or approach the open
    # domain's boundary. Distances remain exact rational at every refinement.
    for k in range(72):
        f=F(1,2**k)
        if case=='square':
            cap=min(A,h);x=A-(A*f/4 if opened else 0);g=cap*(1-f) if strict and cap==h else cap
            # Keep y=x-g within the symmetric interval, including if near midpoint.
            yield x,x-g
        else:
            cap=h if W is None else min(W,h)
            g=cap*(1-f) if (strict and cap==h or opened and W is not None and cap==W) else cap
            yield A,A+g
def check_false(case,A,W,h,strict,opened,e,strict_output):
    for x,y in candidates(case,A,W,h,strict,opened):
        u=abs(x-y)
        if strict and u>=h or not strict and u>h:continue
        if case=='square':
            if opened and max(abs(x),abs(y))>=A or max(abs(x),abs(y))>A:continue
            gap=abs(x*x-y*y)
        else:
            if min(x,y)<A or W is not None and (max(x,y)>A+W or opened and max(x,y)==A+W):continue
            gap=abs(1/x-1/y)
        if gap>e or strict_output and gap==e:return True
    return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(567);C=Counter()
    for r in range(1100):
        mode='square' if r%2 else 'reciprocal'
        A=F(g.randint(1,15),g.randint(1,10));h=F(g.randint(1,15),g.randint(1,10))
        W=None if r%3 else F(g.randint(1,10),g.randint(1,10))
        strict,opened=[bool(g.getrandbits(1)) for _ in range(2)]
        s,att=square(A,h,strict,opened) if mode=='square' else reciprocal(A,W,h,strict,opened)
        assert s>0
        if att:
            assert check_false(mode,A,W,h,strict,opened,s,True)
        for e in [s*F(3,4),s,s*F(5,4)]:
            for so in (True,False):
                q=guarantee(s,att,e,so)
                assert q!=check_false(mode,A,W,h,strict,opened,e,so)
                C['exact_boundary_controls']+=1
                if e==s and so:
                    C['same_numeric_supremum_guarantee_flips_on_attainment']+=att
        C['roots']+=1
    example={}
    for mode,A,W in [('square',F(1),None),('reciprocal',F(1),F(1))]:
        for si in (False,True):
            for open_domain in (False,True):
                X=square(A,F(1),si,open_domain) if mode=='square' else reciprocal(A,W,F(1),si,open_domain)
                example[f'{mode}/{si}/{open_domain}']=dict(gap=str(X[0]),attained=X[1],strict_rule_holds=guarantee(*X,X[0],True))
    atomic(a.out,dict(route='sharp_modulus_scope_and_attainment',counts=C,examples=example,
       proof='Square: for separation v, |x+y|≤2M-v on the symmetric interval and the concave v(2M-v) maximizes at min(h,M). Reciprocal: fixed separation v gives the largest change at the smallest allowed x=a, increasing with v, so use min(h,width). Excluded boundaries yield the same supremum by rational approach but may change whether strict output holds. Exact rational counterwitnesses and algebra, not a finite-grid proof of the universal claim.'))
if __name__=='__main__':main()
