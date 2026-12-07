"""Certified rational branch and bound on a closed two-dimensional box."""
from dataclasses import dataclass
from fractions import Fraction as Q
from heapq import heappush,heappop
from math import comb


@dataclass(frozen=True)
class Result:
    status:str
    lo:Q
    hi:Q
    witness:tuple
    leaves:tuple
    splits:int


def validated(terms,box):
    if not isinstance(terms,dict) or len(box)!=2 or len(terms)>81:
        raise ValueError("bounded bivariate problem")
    if any(len(p)!=2 or any(type(i) is not int or not 0<=i<=8 for i in p)
           for p in terms) or any(type(v) not in (Q,int) for v in terms.values()):
        raise ValueError("rational polynomial only")
    if any(len(x)!=2 or any(type(z) not in (Q,int) for z in x) or not x[0]<x[1] for x in box):
        raise ValueError("finite non-degenerate box")
    def q(t):
        x=Q(t)
        if max(x.numerator.bit_length(),x.denominator.bit_length())>128:
            raise ValueError("coordinate bounds")
        return x
    return {p:q(v) for p,v in terms.items() if v},tuple(tuple(q(z) for z in t) for t in box)


def evaluate(poly,x,y):
    return sum((v*x**i*y**j for (i,j),v in poly.items()),Q(0))


def power_interval(lo,hi,k):
    if k==0:
        return Q(1),Q(1)
    a,b=lo**k,hi**k
    if k%2:
        return a,b
    return (Q(0) if lo<=0<=hi else min(a,b),max(a,b))


def interval_bound(poly,box):
    total=Q(0)
    for (i,j),v in poly.items():
        a,b=power_interval(*box[0],i),power_interval(*box[1],j)
        total+=min(v*x*y for x in a for y in b)
    return total


def centered_bound(poly,box):
    (a,b),(c,d)=box
    mid=((a+b)/2,(c+d)/2)
    span=((b-a)/2,(d-c)/2)
    z={}
    for (i,j),v in poly.items():
        for k in range(i+1):
            for l in range(j+1):
                z[k,l]=z.get((k,l),0)+v*comb(i,k)*comb(j,l)*mid[0]**(i-k)*mid[1]**(j-l)
    return interval_bound(z,tuple((-r,r) for r in span))


def bernstein(poly,box):
    m=max((i for i,j in poly),default=0)
    n=max((j for i,j in poly),default=0)
    (a,b),(c,d)=box
    e,f=b-a,d-c
    power=[[Q(0)]*(n+1) for _ in range(m+1)]
    for (i,j),val in poly.items():
        for k in range(i+1):
            for l in range(j+1):
                power[k][l]+=val*comb(i,k)*comb(j,l)*a**(i-k)*c**(j-l)*e**k*f**l
    return tuple(tuple(sum((power[k][l]*Q(comb(i,k),comb(m,k))*Q(comb(j,l),comb(n,l))
                           for k in range(i+1) for l in range(j+1)),Q(0))
                       for j in range(n+1)) for i in range(m+1))


def halve(points):
    q=tuple(points)
    left=[q[0]];right=[q[-1]]
    while len(q)>1:
        q=tuple((x+y)/2 for x,y in zip(q,q[1:]))
        left.append(q[0])
        right.append(q[-1])
    return tuple(left),tuple(reversed(right))


def half_matrix(b,axis):
    if axis==0:
        p=tuple(halve(q) for q in zip(*b))
        return tuple(zip(*(a for a,c in p))),tuple(zip(*(c for a,c in p)))
    p=tuple(halve(q) for q in b)
    return tuple(a for a,c in p),tuple(c for a,c in p)


def split(box,i):
    a,b=box[i]
    m=(a+b)/2
    u=list(box);v=list(box)
    u[i]=(a,m);v[i]=(m,b)
    return tuple(u),tuple(v)


def low(tree):
    return min(min(row) for row in tree)


def monotone_face(grid):
    """Derivative Bernstein signs certify that a minimum lies on one face."""
    axes={}
    b=grid
    while len(axes)<2:
        changed=False
        for axis in (0,1):
            if axis in axes:
                continue
            rows=b if axis==0 else tuple(zip(*b))
            diffs=tuple(v-u for prev,nxt in zip(rows,rows[1:]) for u,v in zip(prev,nxt))
            if all(d>=0 for d in diffs):
                side=0
            elif all(d<=0 for d in diffs):
                side=1
            else:
                continue
            face=rows[0] if side==0 else rows[-1]
            b=(face,) if axis==0 else tuple((v,) for v in face)
            axes[axis]=side
            changed=True
        if not changed:
            break
    return low(b),axes


def seek(terms,rect,*,tol=Q(1,10000),budget=96,method="bernstein",
         strategy="widest",agent=None,observer=None,starting=()):
    p,root=validated(terms,rect)
    if not 1<=budget<=1024 or not 0<tol<=1 or method not in ("interval","centered","bernstein","monotone"):
        raise ValueError("bounded method")
    array=bernstein(p,root) if method in ("bernstein","monotone") else None
    bounder=centered_bound if method=="centered" else interval_bound
    def bound(x,m):
        if m is None:
            return bounder(p,x)
        return monotone_face(m)[0] if method=="monotone" else low(m)
    def point(box,m):
        if method=="monotone":
            _,side=monotone_face(m)
            return tuple(x[side[i]] if i in side else sum(x)/2 for i,x in enumerate(box))
        return tuple((a+b)/2 for a,b in box)
    witness=point(root,array)
    best=evaluate(p,*witness)
    for x in root[0]:
        for y in root[1]:
            q=evaluate(p,x,y)
            if q<best:
                best,witness=q,(x,y)
    if len(starting)>32:
        raise ValueError("too many starting points")
    for x in starting:
        if (len(x)!=2 or any(type(v) not in (Q,int) or not a<=v<=b or
                  max(Q(v).numerator.bit_length(),Q(v).denominator.bit_length())>512
                  for (a,b),v in zip(root,x))):
            raise ValueError("invalid starting point")
        q=evaluate(p,*x)
        if q<best:
            best,witness=q,tuple(x)
    frontier=[(bound(root,array),(),root,array)]
    for step in range(budget):
        current,path,box,m=frontier[0]
        if best-current<=tol:
            break
        heappop(frontier)
        l=tuple(b-a for a,b in box)
        if strategy=="axis0":
            i=0
        elif strategy=="alternating":
            i=len(path)%2
        elif strategy=="widest":
            i=int(l[1]>l[0])
        elif strategy in ("gain","agent"):
            if m is None:
                raise ValueError("this strategy requires Bernstein coefficients")
            if strategy=="gain":
                options=tuple(half_matrix(m,i) for i in (0,1))
                i=max(range(2),key=lambda i:(min(low(q) for q in options[i]),l[i]))
            else:
                if agent is None:
                    raise ValueError("no axis selector")
                i=agent(box,m)
        else:
            raise ValueError("unknown strategy")
        if type(i) is not int or i not in (0,1):
            raise ValueError("invalid proposed axis")
        if observer is not None:
            observer(box,m)
        mats=(None,None) if m is None else half_matrix(m,i)
        for child,(x,a) in enumerate(zip(split(box,i),mats)):
            z=point(x,a)
            val=evaluate(p,*z)
            if val<best:
                best,witness=val,z
            heappush(frontier,(bound(x,a),(*path,(i,child)),x,a))
    lowest=frontier[0][0]
    return Result("enclosed" if best-lowest<=tol else "budget",lowest,best,witness,
                  tuple(sorted(path for b,path,_,_ in frontier)),len(frontier)-1)


def check(terms,rect,result,method,*,tol=Q(1,10000)):
    p,root=validated(terms,rect)
    if method not in ("bernstein","interval","centered","monotone") or result.status not in ("enclosed","budget"):
        return False
    z=result.witness
    if len(z)!=2 or any(not a<=q<=b for (a,b),q in zip(root,z)) or evaluate(p,*z)!=result.hi:
        return False
    paths=result.leaves
    if not 1<=len(paths)<=1025 or result.splits!=len(paths)-1 or len(set(paths))!=len(paths):
        return False
    def coverage(group,depth,box):
        if len(group)==1 and len(group[0])==depth:
            # Rebuild independently from power coefficients, not cached de Casteljau.
            if method in ("interval","centered"):
                return (centered_bound if method=="centered" else interval_bound)(p,box)
            b=bernstein(p,box)
            return monotone_face(b)[0] if method=="monotone" else low(b)
        if depth>1024 or not all(len(g)>depth for g in group):
            raise ValueError("overlapping or missing boxes")
        a=group[0][depth][0]
        if a not in (0,1) or any(g[depth][0]!=a or g[depth][1] not in (0,1) for g in group):
            raise ValueError("invalid partition")
        child0=[g for g in group if g[depth][1]==0]
        child1=[g for g in group if g[depth][1]==1]
        if not child0 or not child1:
            raise ValueError("incomplete partition")
        x,y=split(box,a)
        return min(coverage(child0,depth+1,x),coverage(child1,depth+1,y))
    try:
        lower=coverage(paths,0,root)
    except (ValueError,IndexError,TypeError,RecursionError):
        return False
    return (result.lo==lower and result.lo<=result.hi and
            (result.status=="enclosed")== (result.hi-result.lo<=tol))
