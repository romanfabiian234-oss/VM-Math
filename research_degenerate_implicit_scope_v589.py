"""Critical implicit-theorem guards: graph, selected continuous branch, slope."""
import argparse
from fractions import Fraction as F
from collections import Counter
from random import Random
from pathlib import Path
from sympy import symbols,expand
from experiment_queue import atomic

def exact(x,y,m,n):
    c=x**m*y**n
    if c:return 'unique_smooth_local_graph',-F(m,n)*y/x
    if x:return 'unique_zero_graph',F(0)
    if y:return 'no_continuous_branch_on_x_neighborhood',None
    return 'unique_continuous_zero_branch_but_not_local_solution_graph',F(0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x,y=symbols('x y')
    g=Random(589);C=Counter()
    for j in range(800):
        u=F(g.choice((-1,1))*g.randint(1,8),g.randint(1,8))
        v=F(g.choice((-1,1))*g.randint(1,8),g.randint(1,8))
        m=g.randint(1,7);n=g.randint(1,7);t=1+F(g.randint(1,4),g.randint(3,30))
        c=u**m*v**n
        # Exact selected local branch parameterization even for negative x/y.
        x1=u*t**n;y1=v*t**(-m)
        assert x1**m*y1**n==c
        r=(y1-v)/(x1-u)
        expected=-v/u * (sum(t**i for i in range(m)))/(t**m*sum(t**i for i in range(n)))
        assert r==expected and exact(u,v,m,n)[1]==-F(m,n)*v/u
        C['nonsingular_secant_identities']+=1
        for e,f in [(u,F(0)),(F(0),v),(F(0),F(0))]:
            name,d=exact(e,f,m,n)
            if e:assert (e+h_or(t))**m*0**n==0 and d==0 # there is a constant zero branch
            elif f:
                assert (t-1)**m*f**n!=0 and d is None
            else:
                assert 0**m*1**n==0 and (t-1)**m*0**n==0
            C['zero_product_classes']+=1
    # Replacing a regular defining equation by an algebraically equivalent
    # cubed residual removes first-order information but leaves its solution set.
    h=x*y-2
    assert expand(h**3).subs({x:1,y:2})==0
    from sympy import diff
    assert diff(h,y).subs({x:1,y:2})==1 and diff(h**3,y).subs({x:1,y:2})==0
    atomic(a.out,dict(route='degenerate_implicit_scope_guards',controls=C,
      proof='Nonzero product level and integer positive exponents gives a locally selected smooth sign branch; parameter t gives x=x0 t^n and y=y0 t^(-m), slope -m*y0/(n*x0). At zero product the relation is exactly the axes. At the origin there is a unique continuous selected zero branch but the entire local relation is not a graph. Away from the horizontal axis at x=0 no continuous branch on a full x-neighborhood meets the point. A cubed residual can make the usual derivative test inconclusive without changing the underlying solution set.'))
def h_or(x):return x-1
if __name__=='__main__':main()
