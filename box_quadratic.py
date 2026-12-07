"""All exact candidates for the minimum of a bivariate quadratic on a box."""
from dataclasses import dataclass
from fractions import Fraction as Q
from box2d import validated,evaluate


@dataclass(frozen=True)
class Exact:
    optimum:Q
    point:tuple
    candidates:tuple


def candidates(poly,box):
    if any(i+j>2 for i,j in poly):
        raise ValueError("quadratic only")
    u=poly.get((1,0),0)
    v=poly.get((0,1),0)
    a=2*poly.get((2,0),0)
    b=poly.get((1,1),0)
    c=2*poly.get((0,2),0)
    (lx,hx),(ly,hy)=box
    out={(x,y) for x in (lx,hx) for y in (ly,hy)}
    if c:
        for x in (lx,hx):
            t=-(b*x+v)/c
            if ly<=t<=hy:
                out.add((x,t))
    if a:
        for y in (ly,hy):
            t=-(b*y+u)/a
            if lx<=t<=hx:
                out.add((t,y))
    d=a*c-b*b
    if d:
        x,y=Q(b*v-c*u)/d,Q(b*u-a*v)/d
        if lx<=x<=hx and ly<=y<=hy:
            out.add((x,y))
    # A stationary line for a singular Hessian continues to the boundary,
    # with constant objective along that line, already covered by edge tests.
    return tuple(sorted(out))


def minimize(terms,domain):
    p,box=validated(terms,domain)
    vals=candidates(p,box)
    v,z=min((evaluate(p,*q),q) for q in vals)
    return Exact(v,z,vals)


def verify(terms,domain,result):
    # Alternate construction of all stationary candidates using exact linear solving.
    from linear_goal import solve
    p,box=validated(terms,domain)
    if any(i+j>2 for i,j in p):
        return False
    a=2*p.get((2,0),0)
    b=p.get((1,1),0)
    c=2*p.get((0,2),0)
    u=p.get((1,0),0)
    v=p.get((0,1),0)
    pins={(x,y) for x in box[0] for y in box[1]}
    def put(z):
        if all(l<=s<=h for (l,h),s in zip(box,z)):
            pins.add(tuple(z))
    for i,t in enumerate((a,c)):
        for constant in box[1-i]:
            c0=(u,v)[i]+b*constant
            s=solve(1,[({0:t},-c0)],{0:1})
            if s.status=="proved":
                put((s.answer,constant) if i==0 else (constant,s.answer))
    rows=[({0:a,1:b},-u),({0:b,1:c},-v)]
    fx,fy=solve(2,rows,{0:1}),solve(2,rows,{1:1})
    if fx.status==fy.status=="proved":
        put((fx.answer,fy.answer))
    return (tuple(sorted(pins))==result.candidates and result.point in pins and
            evaluate(p,*result.point)==result.optimum and
            result.optimum==min(evaluate(p,*q) for q in pins))
