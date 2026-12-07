"""Exact bivariate quadratic minimization on a closed rational polygon."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from box2d import evaluate
from constrained_box import _problem


@dataclass(frozen=True)
class Result:
    optimum: Q | None
    point: tuple | None
    vertices: tuple
    candidates: tuple


def _inputs(terms, rect, guards):
    p, box, cs = _problem(terms, rect, guards)
    if any(i+j > 2 for i,j in p) or any(i+j > 1 for g in cs for i,j in g):
        raise ValueError("quadratic objective and affine guards required")
    return p, box, cs


def affine(x, y, c):
    return {(1, 0): x, (0, 1): y, (0, 0): c}


def clip(vertices, guard):
    out = []
    if not vertices:
        return ()
    for a,b in zip(vertices[-1:]+vertices[:-1], vertices):
        u,v = evaluate(guard,*a), evaluate(guard,*b)
        if (u < 0 < v) or (v < 0 < u):
            out.append(tuple(x+(y-x)*u/(u-v) for x,y in zip(a,b)))
        if v >= 0:
            out.append(b)
    return tuple(dict.fromkeys(out))


def _gradient(p):
    return ({(i-1,j):i*v for (i,j),v in p.items() if i},
            {(i,j-1):j*v for (i,j),v in p.items() if j})


def _line(g):
    return tuple(g.get(k,Q(0)) for k in ((1,0),(0,1),(0,0)))


def _intersect(g,h):
    a,b,c = _line(g)
    d,e,f = _line(h)
    det = a*e-b*d
    return ((b*f-e*c)/det, (d*c-a*f)/det) if det else None


def _result(p, verts, pins):
    verts, pins = tuple(sorted(verts)), tuple(sorted(pins))
    if not pins:
        return Result(None,None,verts,pins)
    v,z = min((evaluate(p,*x),x) for x in pins)
    return Result(v,z,verts,pins)


def clipped_vertices(box, cs):
    (x,X),(y,Y) = box
    vertices = ((x,y),(X,y),(X,Y),(x,Y))
    for g in cs:
        vertices = clip(vertices,g)
    return vertices


def minimize(terms, rect, guards):
    p, box, cs = _inputs(terms,rect,guards)
    vertices = clipped_vertices(box,cs)
    if not vertices:
        return _result(p,(),())
    gx,gy = _gradient(p)
    pins = set(vertices)
    for a,b in zip(vertices[-1:]+vertices[:-1],vertices):
        dx,dy = (t-s for s,t in zip(a,b))
        va = dx*evaluate(gx,*a)+dy*evaluate(gy,*a)
        vb = dx*evaluate(gx,*b)+dy*evaluate(gy,*b)
        if (va < 0 < vb) or (vb < 0 < va):
            t = va/(va-vb)
            pins.add((a[0]+t*dx,a[1]+t*dy))
    at = _intersect(gx,gy)
    if at is not None and all(l<=z<=h for (l,h),z in zip(box,at)) and all(
            evaluate(g,*at)>=0 for g in cs):
        pins.add(at)
    # For a singular Hessian any stationary line reaches the boundary,
    # retaining its objective value; an entire constant edge needs only its endpoints.
    return _result(p,vertices,pins)


def _boundaries(box, cs):
    (x,X),(y,Y) = box
    return (*cs, affine(1,0,-x),affine(-1,0,X),affine(0,1,-y),affine(0,-1,Y))


def boundary_vertices(box, cs):
    constraints = _boundaries(box,cs)
    vertices = set()
    for g,h in combinations(constraints,2):
        a,b,c = _line(g)
        d,e,f = _line(h)
        # Deliberately don't reuse the clipping intersection helper.
        if a*e==b*d:
            continue
        if a:
            yy = (d*c-a*f)/(a*e-b*d)
            at = (-(c+b*yy)/a, yy)
        else:
            yy = -c/b
            at = (-(f+e*yy)/d, yy)
        if all(evaluate(g,*at)>=0 for g in constraints):
            vertices.add(at)
    return vertices


def verify(terms, rect, guards, result):
    """Independently enumerate half-plane vertices and edge extrema."""
    from linear_goal import solve
    p, box, cs = _inputs(terms,rect,guards)
    constraints = _boundaries(box,cs)
    vertices = boundary_vertices(box,cs)
    if not vertices:
        return result==_result(p,(),())
    points = set(vertices)
    for g in constraints:
        a,b,_ = _line(g)
        if not (a or b):
            continue
        edge = sorted(z for z in vertices if evaluate(g,*z)==0)
        # Include every adjacent arrangement vertex on this line: clipping
        # may retain collinear vertices where additional guards touch.
        for s,t in zip(edge,edge[1:]):
            m = tuple((u+v)/2 for u,v in zip(s,t))
            f0,f1,fm = (evaluate(p,*z) for z in (s,t,m))
            aa = 2*(f0+f1-2*fm)
            bb = f1-f0-aa
            if aa and 0 < (r := -bb/(2*aa)) < 1:
                points.add(tuple(u+r*(v-u) for u,v in zip(s,t)))
    a,b,c = (p.get(k,Q(0)) for k in ((2,0),(1,1),(0,2)))
    rows = [({0:2*a,1:b},-p.get((1,0),0)),({0:b,1:2*c},-p.get((0,1),0))]
    sx,sy = (solve(2,rows,{i:1}) for i in range(2))
    if sx.status==sy.status=="proved" and all(
            evaluate(g,sx.answer,sy.answer)>=0 for g in constraints):
        points.add((sx.answer,sy.answer))
    return result==_result(p,vertices,points)
