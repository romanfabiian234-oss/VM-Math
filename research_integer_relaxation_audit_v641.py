"""Manually scoped external ILP checks, numeric coefficients only."""
import argparse
import itertools
import math
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_congruence_exact_input_v639 import solve


def lp(box,hs,objective):
    x0,x1,y0,y1=box
    closed=[(1,0,x1),(-1,0,-x0),(0,1,y1),(0,-1,-y0),*hs]
    pts=set()
    for (a,b,c),(A,B,C) in itertools.combinations(closed,2):
        det=a*B-A*b
        if det:
            x,y=Fraction(c*B-C*b,det),Fraction(a*C-A*c,det)
            if all(a*x+b*y<=c for a,b,c in closed):
                pts.add((x,y))
    if not pts:
        return None
    a,b=objective
    value=max(a*x+b*y for x,y in pts)
    return value,min((x,y) for x,y in pts if a*x+b*y==value)


def audit(box,hs,objective):
    x0,x1,y0,y1=box
    a,b=objective
    L,(x,y)=lp(box,hs,objective)
    exact=solve([],box,[(*row,'<=') for row in hs],objective,'max')
    def good(xx,yy):
        return x0<=xx<=x1 and y0<=yy<=y1 and all(a*xx+b*yy<=c for a,b,c in hs)
    ref=sorted((a*i+b*j,i,j) for i,j in itertools.product(range(x0,x1+1),range(y0,y1+1)) if good(i,j))
    optimum=ref[-1][0]
    opt=[(i,j) for value,i,j in ref if value==optimum]
    assert exact==(optimum,min(opt),len(opt))
    corners=set(itertools.product({math.floor(x),math.ceil(x)},{math.floor(y),math.ceil(y)}))
    rounded=[(i,j) for i,j in corners if good(i,j)]
    best=max((a*i+b*j for i,j in rounded),default=None)
    return exact,L,len(rounded),best,bool(good(round(x),round(y)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    examples=[
        ("applied-mathematical-programming-9.4",(0,9,0,6),[(1,1,6),(5,9,45)],(5,8),(40,Fraction(165,4))),
        ("furini-2.1",(0,9,0,12),[(6,21,77),(8,3,36)],(2,3),(13,Fraction(15))),
        ("furini-2.2",(0,7,0,14),[(2,1,14),(1,8,32)],(5,3),(36,Fraction(110,3))),
        ("furini-2.3",(0,5,0,3),[(6,10,30),(-6,3,4)],(4,7),(20,Fraction(814,39))),
        ("ntu-or-problem-1",(0,12,0,4),[(2,5,20),(2,-1,4)],(3,2),(13,Fraction(46,3))),
    ]
    out=[]
    for root,box,hs,o,expected in examples:
        (opt,witness,ties),relax,rounded,best,nearest=audit(box,hs,o)
        assert (opt,relax)==expected,(root,opt,relax,expected)
        assert relax>=opt
        out.append(dict(root=root,floor_relaxation_gap=math.floor(relax)-opt,
            feasible_roundings=rounded,rounding_can_certify_exact_optimum=best==opt,nearest_feasible=nearest))
    full=examples[-1]
    assert lp(full[1],full[2],full[3])==(Fraction(46,3),(Fraction(10,3),Fraction(8,3)))
    strict=audit((1,12,1,4),full[2],full[3])
    assert strict[0][0]==full[4][0]
    # NTU problem 3 is the same AMP source geometry after swapping coordinates.
    mirror=audit((0,6,0,9),[(1,1,6),(9,5,45)],(8,5))
    assert mirror[:2]==((40,(5,0),1),Fraction(165,4))
    atomic(args.out,dict(route="external_numerical_audit_given_plans_not_profile_accuracy",
         independent_roots=len(out),branch_trace_out_of_scope=True,coordinate_swap_not_independent=True,
         ntu_positive_vs_nonnegative_optimal_value_same=True,
         stats=[{k:(str(v) if isinstance(v,Fraction) else v) for k,v in x.items()} for x in out]))
if __name__=="__main__":
    main()
