"""Sharp distance, feasibility, and witness types for ellipsoid/plane questions."""
import argparse
from pathlib import Path
from random import Random
from collections import Counter
from sympy import Matrix,Rational,sqrt,simplify
from experiment_queue import atomic

def classify(Q,c,R,n,h):
    d=len(c)
    assert Q==Q.T and R>0 and d>=2 and n.norm()!=0
    if any(Q[:k,:k].det()<=0 for k in range(1,d+1)):return None
    v=Q.inv()*n;k=(n.T*v)[0];a=h-(n.T*c)[0];N=(n.T*n)[0]
    if a*a>R*k:
        s=1 if a>0 else -1
        e=c+s*sqrt(R/k)*v
        p=e+(h-(n.T*e)[0])*n/N
        return 'separate_unique',simplify(abs(a)/sqrt(N)-sqrt(R*k/N)),e,p
    w=a*v/k
    if a*a==R*k:return 'tangent_unique',0,c+w,c+w
    q=n.T.nullspace()[0];assert (q.T*Q*w)[0]==0
    e=c+w+sqrt((R-(w.T*Q*w)[0])/(q.T*Q*q)[0])*q
    return 'intersect',0,e,e

def main():
    P=argparse.ArgumentParser();P.add_argument('--threads',type=int,required=True);P.add_argument('--out',type=Path,required=True);a=P.parse_args()
    Q=Matrix([[1,1],[1,5]]);c=Matrix([-2,2]);n=Matrix([1,1])
    s,d,x,y=classify(Q,c,16,n,8)
    assert s=='separate_unique' and d==2*sqrt(2) and x==Matrix([2,2]) and y==Matrix([4,4])
    g=Random(603);C=Counter()
    for i in range(180):
        u=g.randint(2,5);B=Matrix(u,u,lambda i,j:(g.choice([-3,-2,2,3]) if i==j else g.randint(-2,2) if i<j else 0))
        Q=B.T*B;c=Matrix([g.randint(-3,3) for _ in range(u)])
        k=g.randrange(u);v=Matrix([int(j==k) for j in range(u)]);n=B.T*v
        R=g.randint(1,9)**2;r=sqrt(R)
        # For these choices n^T Q^-1 n=1, giving exactly rational support positions.
        assert (n.T*Q.inv()*n)[0]==1
        for delta in (-r-1,-r,r/2,r,r+1):
            h=(n.T*c)[0]+delta;o,w,x,y=classify(Q,c,R,n,h)
            assert simplify(((x-c).T*Q*(x-c))[0]-R)==0 and simplify((n.T*y)[0]-h)==0
            assert simplify((x-y).norm()-w)==0
            if o=='separate_unique':
                # Independent gradient normal certificate.
                U=Q*(x-c);assert U*n.T-n*U.T==Matrix.zeros(u,u)
            C[o]+=1
    atomic(a.out,dict(route='ellipsoid_plane_exact_goal_roles',counts=C,
      proof='For d≥2 and symmetric positive-definite Q, the extent in n is sqrt(R nᵀQ⁻¹n) by Cauchy-Schwarz. Outside the extent a unique support point and its orthogonal projection witness the exact shortest distance, not just stationarity. A touching plane has distance zero and one contact; in the interior range, use a Q-orthogonal direction in the plane to produce a boundary witness. Reject semidefinite/indefinite forms under this theorem and do not treat this one as an arbitrary nearest-curve rule.',
      source='Waterloo MATH 247 implicit-function/Lagrange worksheet question 7(b), with fresh generated rational controls.'))
if __name__=='__main__':main()
