"""Reduce a certified thin affine feasible region to one exact parameter."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb
from affine_box import boundary_vertices,clipped_vertices
from box2d import evaluate
from constrained_box import _problem
from polynomial_extrema import check_extrema,extrema
from rational_sign import value


@dataclass(frozen=True)
class Slice:
    status: str
    lo: Q | None
    hi: Q | None
    point: tuple | None
    vertices: tuple
    proof: object = None


def _endpoint_data(p, verts):
    if not verts:
        return Slice("infeasible",None,None,None,verts)
    if len(verts)==1:
        v=evaluate(p,*verts[0])
        return Slice("exact",v,v,verts[0],verts)
    a,b=verts[0],verts[-1]
    u,v=(y-x for x,y in zip(a,b))
    if any(u*(y-a[1])!=v*(x-a[0]) for x,y in verts):
        return None
    return a,(u,v)


def _compose(p,a,d):
    poly=[Q(0)]*(max((i+j for i,j in p),default=0)+1)
    for (i,j),c in p.items():
        for k in range(i+1):
            for l in range(j+1):
                poly[k+l]+=c*comb(i,k)*comb(j,l)*a[0]**(i-k)*a[1]**(j-l)*d[0]**k*d[1]**l
    while poly and not poly[-1]:
        poly.pop()
    return tuple(poly)


def _sample(poly,proof):
    # A realizable upper value, not merely an upper bound at a root interval.
    ts=(Q(0),Q(1),*((l+r)/2 for l,r in proof.critical))
    return min((value(poly,t),t) for t in ts)


def _constraints(terms,box,guards,tol):
    p,b,cs=_problem(terms,box,guards)
    if not 0<tol<=1 or any(i+j>1 for g in cs for i,j in g):
        raise ValueError("affine guards and bounded positive tolerance required")
    return p,b,cs


def minimize(terms,box,guards,*,tol=Q(1,1000)):
    p,b,cs=_constraints(terms,box,guards,tol)
    verts=tuple(sorted(clipped_vertices(b,cs)))
    shape=_endpoint_data(p,verts)
    if isinstance(shape,Slice) or shape is None:
        return shape
    a,d=shape
    poly=_compose(p,a,d)
    if len(poly)>13:
        return None
    try:
        proof=extrema(poly,0,1,error=tol,form="stationary",cap=300)
    except OverflowError:
        return None
    if proof.status!="enclosed":
        return None
    lo=proof.minimum[0]
    hi,t=_sample(poly,proof)
    point=tuple(u+t*v for u,v in zip(a,d))
    if not lo<=hi<=lo+tol:
        return None
    return Slice("exact" if lo==hi else "enclosed",lo,hi,point,verts,proof)


def verify(terms,box,guards,result,*,tol=Q(1,1000)):
    p,b,cs=_constraints(terms,box,guards,tol)
    verts=tuple(sorted(boundary_vertices(b,cs)))
    if verts!=result.vertices:
        return False
    shape=_endpoint_data(p,verts)
    if isinstance(shape,Slice):
        return shape==result
    if shape is None or result.proof is None or result.point is None:
        return False
    a,d=shape
    poly=_compose(p,a,d)
    degree=max((i+j for i,j in p),default=0)
    if degree>16 or len(poly)>13 or len(poly)>degree+1:
        return False
    # A polynomial identity check independent of the binomial expansion.
    for j in range(degree+1):
        t=Q(j,max(1,degree))
        if value(poly,t)!=evaluate(p,*(u+t*v for u,v in zip(a,d))):
            return False
    if not check_extrema(poly,0,1,result.proof,form="stationary"):
        return False
    i=0 if d[0] else 1
    t=(result.point[i]-a[i])/d[i]
    if not 0<=t<=1 or result.point!=tuple(u+t*v for u,v in zip(a,d)):
        return False
    return (evaluate(p,*result.point)==result.hi and result.lo==result.proof.minimum[0]
            and result.lo<=result.hi<=result.lo+tol and
            result.status==("exact" if result.lo==result.hi else "enclosed"))
