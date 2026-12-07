"""Certified support bounds for convex quartics on an affine polygon."""
from dataclasses import dataclass
from fractions import Fraction as Q
from affine_box import clipped_vertices,boundary_vertices
from box2d import evaluate
from box_convex import convex,derivative,hessian,tile_proof,verify_tiles
from constrained_box import _problem


@dataclass(frozen=True)
class Support:
    status: str
    lo: Q | None = None
    hi: Q | None = None
    point: tuple | None = None
    vertices: tuple = ()
    tiles: tuple = ()


def _inputs(terms,box,guards,tol):
    p,b,cs=_problem(terms,box,guards)
    if not 0<tol<=1 or any(i+j>1 for g in cs for i,j in g):
        raise ValueError("affine guards and bounded positive tolerance required")
    if any(i+j>4 for i,j in p):
        return None
    return p,b,cs


def _dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def _delta(a,b):
    return tuple(x-y for x,y in zip(a,b))


def _grad(dp,z):
    return tuple(evaluate(g,*z) for g in dp)


def _checked_support(p,z,grad,vv):
    hi=evaluate(p,*z)
    return hi+min(_dot(grad,_delta(w,z)) for w in vv),hi


def _edge(dp,a,b):
    d=_delta(b,a)
    if _dot(d,_grad(dp,a))>=0:
        return a
    if _dot(d,_grad(dp,b))<=0:
        return b
    lo,hi=Q(0),Q(1)
    for _ in range(20):
        t=(lo+hi)/2
        z=tuple(x+t*y for x,y in zip(a,d))
        v=_dot(d,_grad(dp,z))
        if not v:
            return z
        if v<0:
            lo=t
        else:
            hi=t
    return z


def minimize(terms,box,guards,*,tol=Q(1,1000),edge="lazy"):
    if edge not in ("lazy","always","never"):
        raise ValueError("unknown edge schedule")
    inp=_inputs(terms,box,guards,tol)
    if inp is None:
        return Support("not_certified")
    p,b,cs=inp
    vv=clipped_vertices(b,cs)
    if not vv:
        return Support("not_certified")
    h=hessian(p)
    tiles=()
    if not convex(h,b,Q(0)):
        tiles=tile_proof(h,b,Q(0),cap=12)
        if not tiles:
            return Support("not_certified")
    dp=tuple(derivative(p,i) for i in (0,1))
    center=tuple(sum(x)/len(vv) for x in zip(*vv))
    plateau=min((evaluate(p,*q),q) for q in (*vv,center))
    def edge_candidates(best):
        for a,c in zip(vv,vv[1:]+vv[:1]):
            z=_edge(dp,a,c)
            best=min(best,(evaluate(p,*z),z))
        return best
    def inside(q):
        return all(l<=x<=r for (l,r),x in zip(b,q)) and all(evaluate(g,*q)>=0 for g in cs)
    ceil=1<<24

    def refine(start):
        z=start
        # Rounded proposals are never trusted as feasible unconditionally.
        for _ in range(14):
            g=_grad(dp,z)
            lo,hi=_checked_support(p,z,g,vv)
            if hi-lo<=tol:
                break
            a,k,c=(evaluate(r,*z) for r in h)
            det=a*c-k*k
            if not det:
                break
            direction=((k*g[1]-c*g[0])/det,(k*g[0]-a*g[1])/det)
            nxt=None
            for n in range(12):
                t=Q(1,1<<n)
                w=tuple(Q(round((x+t*d)*ceil),ceil) for x,d in zip(z,direction))
                if inside(w) and evaluate(p,*w)<hi:
                    nxt=w
                    break
            if nxt is None:
                break
            z=nxt
        lo,hi=_checked_support(p,z,_grad(dp,z),vv)
        return lo,hi,z

    if edge=="always":
        plateau=edge_candidates(plateau)
    lo,hi,z=refine(plateau[1])
    if edge=="lazy" and hi-lo>tol:
        best=edge_candidates((hi,z))
        if best[1]!=z:
            l,u,q=refine(best[1])
            if u-l<hi-lo:
                lo,hi,z=l,u,q
    return Support("enclosed" if hi-lo<=tol else "valid_bound",lo,hi,z,tuple(sorted(vv)),tiles)


def verify(terms,box,guards,result,*,tol=Q(1,1000)):
    inp=_inputs(terms,box,guards,tol)
    if inp is None or result.status not in ("enclosed","valid_bound"):
        return False
    p,b,cs=inp
    h=hessian(p)
    if not (verify_tiles(h,b,Q(0),result.tiles) if result.tiles else convex(h,b,Q(0))):
        return False
    vv=tuple(sorted(boundary_vertices(b,cs)))
    if not vv or vv!=result.vertices or result.point is None:
        return False
    z=result.point
    if len(z)!=2 or not all(l<=x<=r for (l,r),x in zip(b,z)) or any(
            evaluate(g,*z)<0 for g in cs):
        return False
    dp=tuple(derivative(p,i) for i in (0,1))
    lo,hi=_checked_support(p,z,_grad(dp,z),vv)
    return result.lo==lo<=hi==result.hi and result.status==("enclosed" if hi-lo<=tol else "valid_bound")
