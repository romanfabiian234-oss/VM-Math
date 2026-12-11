"""Exact temporal inference for strict before/after versus inclusive deadlines."""
import argparse
from collections import Counter
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import closure as ordinary

def strict_closure(n,E):
    # Every edge represents x_v-x_u >= weight (strict flag means >).
    A=[[None]*n for _ in range(n)]
    for i in range(n):A[i][i]=(F(0),False)
    for i,j,q,s in E:
        A[i][j]=max((q,s),A[i][j]) if A[i][j] is not None else (q,s)
    for k in range(n):
        for i in range(n):
            if A[i][k] is None:continue
            q,s=A[i][k]
            for j in range(n):
                if A[k][j] is None:continue
                p,t=A[k][j];v=(q+p,s or t)
                if A[i][j] is None or v>A[i][j]:A[i][j]=v
        if any(A[i][i]>(0,False) for i in range(n)):return None
    return A

def witness(n,E):
    den=lcm(*(F(q).denominator for u,v,q,s in E))
    eps=F(1,2*n*den)
    E2=[(u,v,q+eps if s else q) for u,v,q,s in E]+[(n,u,0) for u in range(n)]
    U=ordinary(n+1,E2)
    if U is None:return None
    W=U[n][:n]
    assert all((W[v]-W[u]>q if s else W[v]-W[u]>=q) for u,v,q,s in E)
    return W
def compare(n,E):
    A=strict_closure(n,E);W=witness(n,E)
    assert (A is None)==(W is None)
    return A,W

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    # Own controlled examples: origin=0, event a strictly after 4, implied finish later by at least 3.
    base=[(0,1,4,True),(1,2,3,False)]
    A,W=compare(3,base)
    assert A[0][2]==(7,True) and compare(3,base+[(2,0,-7,False)])[0] is None
    for gap in (F(1,3),F(1,3000)):
        _,Z=compare(3,base+[(2,0,-(7+gap),False)])
        assert Z is not None and 7<Z[2]-Z[0]<=7+gap
    close=[(u,v,q,False) for u,v,q,s in base]
    assert compare(3,close+[(2,0,-7,False)])[1] is not None
    t=Counter();g=Random(551)
    for z in range(650):
        n=g.randint(2,8)
        ed=[(u,v,F(g.randint(-9,12),g.choice((1,2,3,5))),bool(g.getrandbits(1))) for u in range(n) for v in range(n)
            if u!=v and g.random()<.27]
        A,W=compare(n,ed);t['graphs']+=1;t['infeasible']+=A is None
        if A is None:
            relaxed=[(u,v,q,False) for u,v,q,s in ed]
            t['false_feasible_if_strict_erased']+=compare(n,relaxed)[0] is not None
            continue
        for u in range(n):
            for v in range(n):
                if u==v or A[u][v] is None:continue
                q,s=A[u][v]
                assert (compare(n,ed+[(v,u,-q,False)])[0] is not None)==(not s)
                _,W=compare(n,ed+[(v,u,-(q+F(1,3000)),False)])
                assert W is not None and W[v]-W[u]<=q+F(1,3000)
                t['tight_pairs_checked']+=1;t['unattained']+=s
    atomic(a.out,dict(route='strict_temporal_projection',controls=t,
      own_pair=dict(infimum=7,attained_with_strict=False,attained_with_inclusive=True),
      proof='Rational weights are on a known common lattice, so use an independent epsilon smaller than the minimum nonzero negative cycle gap divided by maximum simple cycle length. Max-plus closure maintains rational value and whether a maximizing path contains a strict edge; a zero cycle containing strictness is impossible. Feasible witnesses are separately checked against original > or >= relations. This is a continuous-clock contract, not integer slot conversion or an English-language classifier.'))
if __name__=='__main__':main()
