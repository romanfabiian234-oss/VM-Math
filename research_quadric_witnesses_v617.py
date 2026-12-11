"""Construct exact feasible points and explicit nonattainment sequences."""
import argparse
from collections import Counter
from random import Random
from pathlib import Path
from sympy import Matrix,Rational,sqrt,simplify,zeros
from experiment_queue import atomic
from research_quadric_projection_attainment_v616 import projection,admit,closest

def dir_sign(A,sgn):
    n=A.rows
    for i in range(n):
        if sgn*A[i,i]>0:
            u=zeros(n,1);u[i]=1;return u
    p=next((i for i in range(n) if A[i,i]!=0),None)
    if p is None:
        for i in range(n):
            for j in range(i+1,n):
                if A[i,j]:
                    u=zeros(n,1);u[i]=1;u[j]=sgn*(1 if A[i,j]>0 else -1);return u
        return None
    I=[i for i in range(n) if i!=p]
    d=A.extract(I,[p]);H=A.extract(I,I)-d*d.T/A[p,p]
    v=dir_sign(H,sgn)
    if v is None:return None
    u=zeros(n,1)
    for j,k in enumerate(I):u[k]=v[j]
    u[p]=-(d.T*v)[0]/A[p,p]
    assert sgn*(u.T*A*u)[0]>0
    return u
def witness(Q,n,R,t):
    V=n/(n.T*n)[0];N=Matrix.hstack(*n.T.nullspace())
    g=N.T*Q*V;G=N.T*Q*N
    c=(V.T*Q*V)[0]*t*t
    k=next((u for u in G.nullspace() if (g.T*u)[0]!=0),None)
    if k is not None and t!=0:
        u=(R-c)/(2*t*(g.T*k)[0])*k
    else:
        if t==0:base=zeros(G.rows,1)
        else:
            c0,params=G.gauss_jordan_solve(g)
            c0=c0.subs({x:0 for x in params})
            base=-t*c0
        r=R-c-((base.T*G*base+2*t*g.T*base)[0])
        if r==0:u=base
        else:
            z=dir_sign(G,1 if r>0 else -1)
            if z is None:return None
            u=base+sqrt(r/(z.T*G*z)[0])*z
    w=t*V+N*u
    assert simplify((n.T*w)[0]-t)==0 and simplify((w.T*Q*w)[0]-R)==0
    return w

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(617);C=Counter()
    for j in range(180):
        d=g.randint(2,4);M=Matrix(d,d,lambda i,k:g.randint(-5,6));Q=M+M.T
        n=Matrix([g.randint(-3,3) for _ in range(d)])
        if n.is_zero_matrix:n[0]=1
        R=Rational(g.randint(-13,13),3);region=projection(Q,n,R)
        for i in range(7):
            t=Rational(g.randint(-12,12),4)
            w=witness(Q,n,R,t)
            assert (w is not None)==admit(region,t)
            C['independent_algebraic_point_checks']+=1
            C['constructed_witnesses']+=w is not None
    Q=Matrix([[0,1],[1,0]]);n=Matrix([1,0])
    assert closest(Q,n,1,0)==(0,False)
    for k in range(1,101):
        t=Rational(1,k)
        v=witness(Q,n,1,t)
        assert v==Matrix([t,Rational(k,2)])
        C['explicit_escape_sequences']+=1
    atomic(a.out,dict(route='constructive_quadric_distance_certificates',counts=C,
       proof='In a given normal slice, a kernel direction with nonzero linear term solves by one exact linear scale. Otherwise complete the square; rational congruence/Schur complements produce a direction of the required quadratic sign, and one square root gives a witness. Verify point membership and plane coordinate directly. For a punctured projection, an explicit sequence approaches the plane via escaping tangent coordinates, proving an unattained infimum rather than just a failed minimizer search.'))
if __name__=='__main__':main()
