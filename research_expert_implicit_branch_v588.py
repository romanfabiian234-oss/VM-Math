"""Local implicit derivative versus global uniqueness on an independent expert prompt."""
import argparse,math
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from sympy import Symbol,exp,diff,simplify
from experiment_queue import atomic
from research_expert_convergence_scope_v581 import tail_bound

def interval_exp(x,N):
    a=sum(x**n/math.factorial(n) for n in range(N+1))
    e=tail_bound(abs(x),N)
    return a-e,a+e
def gap(z,N=28):
    l,u=interval_exp(z,N);L,U=interval_exp(F(2),N)
    if z==2:return F(0),F(0)
    return z*z+2*l-4-2*U,z*z+2*u-4-2*L

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=Symbol('x');y=Symbol('y');z=Symbol('z')
    H=lambda t:t*t+2*exp(t)
    G=H(x*y)-H(2)
    assert simplify(G.subs({x:1,y:2}))==0
    Fx=diff(G,x).subs({x:1,y:2});Fy=diff(G,y).subs({x:1,y:2})
    assert simplify(-Fx/Fy)==-2 and Fy==4+2*exp(2)
    assert simplify(G.subs(y,2/x))==0
    assert gap(F(-5))[0]>0 and gap(F(-4))[1]<0 and gap(F(0))[1]<0
    # H''>0, so a strictly convex function has at most two intersections
    # with this level. Both are witnessed; the negative is not in the same branch.
    assert simplify(diff(H(z),z,2)-(2*exp(z)+2))==0
    controls=Counter();r=Random(587)
    for i in range(550):
        d=F(r.randint(1,900),1000)
        s=F(r.randint(2,16),3)
        assert (s+1/s)**2>=4
        m=(F(2)/(1+d)-2)/d
        assert m==-2/(1+d) and abs(m+2)<=2*d
        t=F(r.randint(-15,-10),3);A,B=gap(t)
        assert A<=B
        controls['exact_secant_checks']+=1
    # Two examples with zero relevant partial; the first has a branch, the second no
    # real graph defined on a full neighborhood of zero.
    assert simplify((y**3-x**3).subs(y,x))==0
    for f in (y**3-x**3,y**2-x**3):assert diff(f,y).subs({x:0,y:0})==0
    atomic(a.out,dict(route='implicit_local_branch_scope',checks=controls,
       source='MIT 18.100B Spring 2025 Problem Set 10, Problem 4.',
       claims=dict(local_y_derivative=-2,exact_selected_branch='2/x (x near 1)',global_unique_real_branch=False,
         other_product_root_bounds=[-5,-4],solution_for_x_zero=False),
       proof='The implicit theorem applies because the y-derivative at the stated point is strictly positive. Independently the equation depends only on z=xy and H(z)=z²+2exp(z) is strictly convex; rational remainder checks bracket a distinct negative product root. This supports local uniqueness and exact slope, not global uniqueness. A vanishing partial alone gives neither existence nor nonexistence. No training.'))
if __name__=='__main__':main()
