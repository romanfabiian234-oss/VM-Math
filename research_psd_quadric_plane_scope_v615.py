"""Handle degenerate quadric boundaries without reusing a full-rank assumption."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
from sympy import Matrix,Rational,sqrt,simplify,zeros
from experiment_queue import atomic

def psd(A):
    if A!=A.T:return False
    while A.rows:
        if any(A[i,i]<0 for i in range(A.rows)):return False
        p=next((i for i in range(A.rows) if A[i,i]>0),None)
        if p is None:return A==zeros(*A.shape)
        I=[i for i in range(A.rows) if i!=p]
        K=A.extract(I,[p]);A=A.extract(I,I)-K*K.T/A[p,p]
    return True
def first_positive_axis(Q):
    d=Q.rows
    i=next(i for i in range(d) if Q[i,i]>0)
    return Matrix([int(i==j) for j in range(d)])

def classify(Q,c,R,n,h):
    if not psd(Q):return 'outside_psd_scope',None,None,None
    assert not n.is_zero_matrix
    z=Q.rank();k=Q.nullspace();m=(n.T*n)[0]
    d=h-(n.T*c)[0]
    if R<0 or R>0 and z==0:return 'empty_boundary',None,None,None
    direction=next((v for v in k if (n.T*v)[0]!=0),None)
    if direction is not None:
        if R==0:y=c
        else:
            i=first_positive_axis(Q);y=c+sqrt(R/(i.T*Q*i)[0])*i
        y=y+((h-(n.T*y)[0])/(n.T*direction)[0])*direction
        return 'intersect_kernel',0,y,y
    if R==0:
        return 'zero_level_affine',abs(d)/sqrt(m),c,c+d*n/m
    q,params=Q.gauss_jordan_solve(n)
    q=q.subs({x:0 for x in params})
    S=(n.T*q)[0];assert S>0 and Q*q==n
    support=sqrt(R*S)
    if z==1 or d*d>=R*S:
        # Rank one is two sheets, so a middle plane can miss both.
        sign=-1 if d<0 else 1
        e=c+sign*sqrt(R/S)*q
        p=e+((h-(n.T*e)[0])/m)*n
        how='rank1_sheets' if z==1 else 'support_or_parallel'
        return how,abs(abs(d)-support)/sqrt(m),e,p
    N=Matrix.hstack(*Q.columnspace())
    v=N*(n.T*N).nullspace()[0]
    w=d*q/S
    assert (n.T*v)[0]==0 and (v.T*Q*w)[0]==0 and (v.T*Q*v)[0]>0
    e=c+w+sqrt((R-(w.T*Q*w)[0])/(v.T*Q*v)[0])*v
    return 'intersect_range',0,e,e

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    q=Matrix([[1,0],[0,0]]);O=Matrix([0,0])
    assert classify(q,O,1,Matrix([1,0]),0)[1]==1 # line between sheets, not touching the boundary
    assert classify(q,O,1,Matrix([0,1]),30)[1]==0 # kernel motion finds a real intersection
    assert classify(Matrix([[1,0],[0,-1]]),O,1,Matrix([1,0]),0)[0]=='outside_psd_scope'
    g=Random(615);C=Counter()
    for i in range(160):
        d=g.randint(2,5);rank=g.randint(1,d)
        T=Matrix(d,d,lambda i,j:g.choice([-2,2]) if i==j else g.randint(-2,2) if i<j else 0)
        B=T[:rank,:];Q=B.T*B;assert psd(Q) and Q.rank()==rank
        c=Matrix([g.randint(-3,3) for _ in range(d)]);n=B[0,:].T
        for D,R in [(-3,1),(0,1),(1,1),(2,0)]:
            h=(n.T*c)[0]+D;o,z,e,w=classify(Q,c,R,n,h)
            assert e is not None and w is not None
            assert simplify(((e-c).T*Q*(e-c))[0]-R)==0 and simplify((n.T*w)[0]-h)==0
            assert simplify((e-w).norm()-z)==0
            C[o]+=1
        if rank<d:
            n=Q.nullspace()[0];o,z,e,w=classify(Q,c,1,n,4)
            assert o=='intersect_kernel' and z==0 and e==w and (n.T*w)[0]==4
            assert simplify(((e-c).T*Q*(e-c))[0]-1)==0
            C[o]+=1
    atomic(args.out,dict(route='singular_quadric_distance_shape_guard',checks=C,
       proof='A PSD level boundary reduces to its positive-definite part plus unrestricted kernel translations. A normal with nonzero kernel component can always be matched by translation when the level set is nonempty. For normal lying in range, solve Qq=n exactly and use Q geometry there. Rank one has just two boundary sheets: an interior plane between them can be disjoint. For zero level the set is affine, not an ellipsoid. A symmetric PSD guard uses exact Schur complements; indefinite cases remain outside this certificate. This gives actual distance/witnesses, not undefined stationarity ratios.'))
if __name__=='__main__':main()
