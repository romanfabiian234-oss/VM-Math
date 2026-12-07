"""Rational tangent bounds under a verified positive-semidefinite Hessian."""
from dataclasses import dataclass
from fractions import Fraction as Q
from box2d import validated,bernstein,low,evaluate,split


@dataclass(frozen=True)
class Support:
    status:str
    mu:Q=Q(0)
    lo:Q|None=None
    hi:Q|None=None
    tangent:tuple=()
    point:tuple=()
    steps:int=0
    tiles:tuple=()


def derivative(p,axis):
    return {(i-1,j) if axis==0 else (i,j-1): (i if axis==0 else j)*w
            for (i,j),w in p.items() if (i if axis==0 else j)}


def product(a,b):
    out={}
    for (i,j),x in a.items():
        for (k,l),y in b.items():
            key=i+k,j+l
            out[key]=out.get(key,Q(0))+x*y
    return {t:v for t,v in out.items() if v}


def shifted(row,c):
    q=dict(row)
    q[(0,0)]=q.get((0,0),Q(0))-c
    return q


def hessian(p):
    dx=derivative(p,0)
    dy=derivative(p,1)
    return derivative(dx,0),derivative(dx,1),derivative(dy,1)


def convex(h,box,mu):
    a,b,c=h
    aa,cc=shifted(a,mu),shifted(c,mu)
    if min(low(bernstein(aa,box)),low(bernstein(cc,box)))<0:
        return False
    det=product(aa,cc)
    for k,v in product(b,b).items():
        det[k]=det.get(k,0)-v
    return low(bernstein(det,box))>=0


def tile_proof(h,box,mu,cap=48):
    # A concrete non-PSD point quickly refutes the proposed scalar bound.
    points=[tuple(sum(v)/2 for v in box),*((x,y) for x in box[0] for y in box[1])]
    for z in points:
        a,b,c=(evaluate(p,*z) for p in h)
        if min(a-mu,c-mu)<0 or (a-mu)*(c-mu)<b*b:
            return None
    frontier=[((),box)]
    leaves=[]
    work=0
    while frontier:
        path,d=frontier.pop()
        if convex(h,d,mu):
            leaves.append(path)
            continue
        if work>=cap:
            return None
        i=int(d[1][1]-d[1][0]>d[0][1]-d[0][0])
        frontier.extend(((*path,(i,j)),b) for j,b in enumerate(split(d,i)))
        work+=1
    return tuple(sorted(leaves))


def verify_tiles(h,box,mu,paths):
    if not 1<=len(paths)<=49 or len(paths)!=len(set(paths)):
        return False
    def rec(box,pat,i):
        if len(pat)==1 and len(pat[0])==i:
            return convex(h,box,mu)
        if not all(len(x)>i for x in pat):
            return False
        a=pat[0][i][0]
        if a not in (0,1) or any(x[i] not in ((a,0),(a,1)) for x in pat):
            return False
        for j,b in enumerate(split(box,a)):
            child=tuple(x for x in pat if x[i][1]==j)
            if not child or not rec(b,child,i+1):
                return False
        return True
    try:
        return rec(box,paths,0)
    except (TypeError,IndexError,RecursionError):
        return False


def choose_mu(h,box):
    if not convex(h,box,Q(0)):
        return None
    hi=min(low(bernstein(h[0],box)),low(bernstein(h[2],box)))
    lo=Q(0)
    if convex(h,box,hi):
        return hi
    for _ in range(7):
        v=(lo+hi)/2
        if convex(h,box,v):
            lo=v
        else:
            hi=v
    return lo


def clamp(v,b):
    a,c=b
    return min(max(a,v),c)


def tangent(p,box,mu,at):
    f=evaluate(p,*at)
    d=[evaluate(derivative(p,i),*at) for i in (0,1)]
    if mu:
        next=tuple(clamp(v-g/mu,z) for v,g,z in zip(at,d,box))
    else:
        next=tuple((a if g>=0 else b) for g,(a,b) in zip(d,box))
    lower=f+sum(g*(a-b)+mu*(a-b)**2/2 for g,a,b in zip(d,next,at))
    return lower,next


def rounded(z,box):
    return tuple(clamp(Q(round(v*(1<<20)),1<<20),b) for v,b in zip(z,box))


def fast_min(terms,box,*,steps=9,tol=Q(1,10000),deep=False):
    p,b=validated(terms,box)
    if not 1<=steps<=40 or not 0<tol<=1:
        raise ValueError("bounded support search")
    h=hessian(p)
    mu=choose_mu(h,b)
    tiles=()
    if mu is None and deep:
        for m in (Q(1),Q(0)):
            z=tile_proof(h,b,m)
            if z:
                mu,tiles=m,z
                break
    if mu is None:
        return Support("not_certified")
    z=tuple(sum(x)/2 for x in b)
    top=evaluate(p,*z)
    lower=None
    anchor=z
    used=0
    for k in range(steps):
        v,trial=tangent(p,b,mu,z)
        used+=1
        if lower is None or v>lower:
            anchor,lower=z,v
        if top-lower<=tol:
            break
        hx,hxy,hy=(evaluate(poly,*z) for poly in h)
        det=hx*hy-hxy*hxy
        best=rounded(trial,b)
        easy=tuple(rounded(tuple((a+c)/2 for a,c in zip(z,trial)),b))
        possible=[z,best,easy]
        if det:
            u,v=(evaluate(derivative(p,i),*z) for i in (0,1))
            step=(z[0]+(hxy*v-hy*u)/det,z[1]+(hxy*u-hx*v)/det)
            possible.append(rounded(step,b))
        value,nxt=min((evaluate(p,*y),y) for y in possible)
        if value>=top:
            break
        top,z=value,nxt
    return Support("enclosed" if top-lower<=tol else "valid_bound",mu,lower,top,anchor,z,used,tiles)


def verify_support(terms,box,result,*,tol=Q(1,10000)):
    p,b=validated(terms,box)
    if result.status not in ("enclosed","valid_bound") or result.mu<0:
        return False
    h=hessian(p)
    passes=verify_tiles(h,b,result.mu,result.tiles) if result.tiles else convex(h,b,result.mu)
    if not passes:
        return False
    for x in (result.tangent,result.point):
        if len(x)!=2 or not all(a<=t<=c for t,(a,c) in zip(x,b)):
            return False
    return (result.hi==evaluate(p,*result.point) and result.lo==tangent(p,b,result.mu,result.tangent)[0]
        and result.hi>=result.lo and (result.status=="enclosed")== (result.hi-result.lo<=tol))
