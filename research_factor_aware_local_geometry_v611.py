"""Certify chosen local algebraic component after exact factorization."""
import argparse
from collections import Counter
from random import Random
from pathlib import Path
from sympy import symbols,diff,Poly,expand,simplify,factor_list
from experiment_queue import atomic
x,y=symbols('x y',real=True)

def derivative_gate(F,pt):
    a=dict(zip((x,y),pt))
    if simplify(F.subs(a))!=0:return 'off_level',None
    P=Poly(F,x,y,domain='QQ')
    if P.is_zero:return 'whole_plane',None
    mul,A=factor_list(P)
    S=[(f.as_expr(),d) for f,d in A if f.as_expr().subs(a)==0]
    if len(S)!=1:return 'multi_component_unresolved',None
    q,m=S[0]
    xx,yy=[simplify(diff(q,w).subs(a)) for w in (x,y)]
    if yy!=0:return 'regular_y_graph',simplify(-xx/yy)
    if xx!=0:return 'regular_x_graph_vertical',None
    return 'singular_unresolved',None

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(611);C=Counter()
    for _ in range(270):
        r=g.randint(-5,5);s=g.randint(-5,5);m=g.randint(-4,4);c=g.randint(-3,3);power=g.choice((1,2,3,5))
        graph=(y-s)-m*(x-r)-c*(x-r)**2
        pnt=(r,s);z=expand(graph**power*(1+(x-r)**2+(y-s)**2))
        assert derivative_gate(z,pnt)==('regular_y_graph',m)
        gd=diff(z,y).subs(dict(zip((x,y),pnt)))
        assert gd==int(power==1)
        C['correct_graph_certificates']+=1
        C['prior_first_derivative_zero_but_recovered']+=power>1
        z0=expand(((x-r)-(y-s)**2)**power*(1+(y-s)**2))
        assert derivative_gate(z0,pnt)==('regular_x_graph_vertical',None)
        crossing=((y-s)-(x-r))*((y-s)+(x-r))
        assert derivative_gate(crossing,pnt)==('multi_component_unresolved',None)
        assert derivative_gate((y-s)**2-(x-r)**3,pnt)==('singular_unresolved',None)
        assert derivative_gate((x-r)+(y-s)-1,pnt)==('off_level',None)
        C['independent_non_graph_or_unresolved_checks']+=4
    atomic(a.out,dict(route='factor_aware_original_local_geometry',counts=C,
       contract='After checking the original equation and domain, factor it exactly. If exactly one distinct factor vanishes at the nominated point, other factors do not change the zero set locally; apply the ordinary nonzero derivative sign test to the active factor, ignoring only its positive multiplicity. Multiple active or singular factors are unresolved unless separate geometric evidence is supplied; no claim of absence. This is not permission to cancel a factor in a rational expression before a domain check.'))
if __name__=='__main__':main()
