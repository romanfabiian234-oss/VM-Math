"""Exact plane distance vs unattained infimum on an arbitrary real quadric level."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
from sympy import Matrix,Rational,sqrt,simplify,oo
from experiment_queue import atomic
from research_psd_quadric_plane_scope_v615 import psd

def square_region(R,m,equal=False):
    if m==0:return ('all' if (R==0 if equal else R>=0) else 'empty',None)
    if equal:
        q=R/m
        return ('empty',None) if q<0 else ('two_points',sqrt(q))
    if m>0:
        return ('empty',None) if R<0 else ('inside',sqrt(R/m))
    return ('all',None) if R>=0 else ('outside',sqrt(R/m))

def projection(Q,n,R):
    assert Q==Q.T and not n.is_zero_matrix and Q.rows>=2
    V=n/((n.T*n)[0]);N=Matrix.hstack(*(n.T).nullspace())
    G=N.T*Q*N;g=N.T*Q*V;q=(V.T*Q*V)[0]
    if G.is_zero_matrix:
        if g.is_zero_matrix:return square_region(R,q,True)
        return ('all',None) if R==0 else ('punctured',None)
    if not psd(G):
        if not psd(-G):return 'all',None
        G,g,q,R=-G,-g,-q,-R
    if any((g.T*k)[0]!=0 for k in G.nullspace()):
        return ('all',None) if R>=0 else ('punctured',None)
    v,params=G.gauss_jordan_solve(g)
    v=v.subs({u:0 for u in params})
    assert G*v==g
    return square_region(R,q-(g.T*v)[0])

def admit(region,z):
    k,r=region
    if k=='all':return True
    if k=='empty':return False
    if k=='punctured':return z!=0
    if k=='inside':return abs(z)<=r
    if k=='outside':return abs(z)>=r
    assert k=='two_points'
    return abs(z)==r
def closest(Q,n,R,h):
    k,r=projection(Q,n,R);scale=n.norm()
    if k=='empty':return oo,False # conventional extended infimum; not a real minimum
    if k=='punctured' and h==0:return 0,False
    if admit((k,r),h):return 0,True
    return simplify(abs(abs(h)-r)/scale),True

def direct2(Q,n,R,h):
    a,b=n
    S=n*h/((n.T*n)[0]);v=Matrix([-b,a])
    A=(v.T*Q*v)[0];B=2*(v.T*Q*S)[0];C=(S.T*Q*S)[0]-R
    return (B!=0 or C==0) if A==0 else B*B>=4*A*C
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    n=Matrix([1,0]);
    assert closest(Matrix([[0,1],[1,0]]),n,1,0)==(0,False)
    assert closest(Matrix([[1,0],[0,-1]]),n,1,0)==(1,True)
    assert closest(Matrix([[1,0],[0,0]]),n,1,0)==(1,True)
    assert closest(Matrix.zeros(2),n,1,0)==(oo,False)
    assert projection(Matrix.diag(1,1,1),Matrix([1,0,0]),1)==('inside',1)
    assert projection(Matrix.diag(1,-1,1),Matrix([1,0,0]),1)==('all',None)
    g=Random(616);C=Counter();categories=Counter()
    for i in range(500):
        x,y,z=[g.randint(-6,6) for _ in range(3)];A=Matrix([[x,y],[y,z]])
        j=Matrix([g.randint(-4,4),g.randint(-4,4)])
        if j.is_zero_matrix:j=n
        R=Rational(g.randint(-18,18),3);region=projection(A,j,R);categories[region[0]]+=1
        for _ in range(12):
            h=Rational(g.randint(-20,20),3)
            assert admit(region,h)==direct2(A,j,R,h)
            C['independent_affine_slice_decisions']+=1
    atomic(a.out,dict(route='quadric_plane_projection_attainment',checks=C,region_types=categories,
      proof='With normal coordinate t centered, restrict the quadratic to an affine plane as wᵀG w+2t gᵀw+t²q. Indefinite G has all real values. With definite-sign G and a linear term in its kernel, all t≠0 may be attainable while t=0 is missing. Otherwise complete the square in the range of G, leaving a signed t² threshold, or an equality when the restriction vanishes. The possible normal coordinates are explicit closed intervals/rays, pairs, the empty set, or the punctured line. Distance is the point-to-projection infimum divided by ||n||. For 2xy=1 and x=0, the distance infimum is zero and is not attained, unlike genuine intersection. Independent bivariate scalar-discriminant checks verify coordinate admission.'))
if __name__=='__main__':main()
