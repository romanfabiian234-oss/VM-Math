"""Exact positive unit-coordinate partition of a three-slot signed chart.

Input display (a, t*r, t*s) in canonical slots; path indices retain the
supplied order. This is a fixed-score diagnosis, not language inference.
"""
from dataclasses import dataclass
from itertools import permutations, product
from math import gcd, isfinite, isqrt, lcm

PATHS=tuple((*ijk,u,v)for ijk in permutations(range(3))for u,v in product(range(4),range(6)))

def divisors(n):
    assert n>0
    for i in range(1,isqrt(n)+1):
        if n%i==0:
            yield i
            if i*i!=n:yield n//i

def atom(x,y,u):
    if u==0:return x+y
    if u==1:return x-y
    if u==2:return x*y
    return x//y if y and x%y==0 else None

def execute(p,x):
    i,j,k,u,v=p
    h=atom(x[i],x[j],u)
    if h is None:return None
    return atom(h,x[k],v) if v<4 else atom(x[k],h,1 if v==4 else 3)

@dataclass(frozen=True)
class Domain:
    # m>0: all multiples of m; m=0: only the finite set points.
    m:int
    points:frozenset=frozenset()
    def contains(self,t):
        return t%self.m==0 if self.m else t in self.points
    def intersect(self,other):
        if self.m and other.m:return Domain(lcm(self.m,other.m))
        pts=other.points if self.m else self.points
        return Domain(0,frozenset(t for t in pts if self.contains(t)and other.contains(t)))

EMPTY=Domain(0);EVERY=Domain(1)

def _monomial(n,e,d,f):
    # d*t**f divides n*t**e, with t positive.
    n,d=abs(n),abs(d)
    if not d:return EMPTY
    if not n:return EVERY
    z=d//gcd(n,d)
    if e==f:return EVERY if z==1 else EMPTY
    if e<f:
        if n%d:return EMPTY
        q=n//d
        return Domain(0,frozenset(t for t in divisors(q)if q%(t**(f-e))==0))
    if e-f==1:return Domain(z)
    assert e-f==2
    # z | t² iff the prime exponents in t are all >= ceil(v_p(z)/2).
    # The smallest qualifying divisor of z is this unique minimal period.
    return Domain(min(t for t in divisors(z)if (t*t)%z==0))

def _domain(a,r,s,p):
    i,j,k,u,v=p
    data=((a,0),(r,1),(s,1))
    (x,e),(y,f),(z,g)=data[i],data[j],data[k]
    if u==3:
        first=_monomial(x,e,y,f)
        if v==3:return _monomial(x,e,y*z,f+g)
        if v==5:return first.intersect(_monomial(y*z,f+g,x,e))
        return first
    if v not in (3,5):return EVERY
    if u==2 or e==f:
        n=x*y if u==2 else x+y if u==0 else x-y
        w=e+f if u==2 else e
        return _monomial(n,w,z,g)if v==3 else _monomial(z,g,n,w)
    # x_i +/- x_j = c + h*t, c=+/-a, x_k=z*t.
    sign=1 if u==0 else -1
    c,h=(x,sign*y)if e==0 else(sign*y,x)
    assert abs(c)==a and g==1
    if v==3:
        # z*t | c+h*t implies t | a.
        return Domain(0,frozenset(t for t in divisors(a)if (c+h*t)%(z*t)==0))
    # c+h*t | z*t implies c+h*t | z*c. Enumerate signed divisors,
    # exclude zero poles, then check the ORIGINAL condition (no converse).
    pts=set()
    for da in divisors(a):
        for dz in divisors(z):
            for d in (da*dz,-da*dz):
                t,rem=divmod(d-c,h)
                if rem==0 and t>0 and (z*t)%d==0:pts.add(t)
    return Domain(0,frozenset(pts))

def _uncancelled(p,x):
    # No division performed. Numerator and denominator have degree <=2
    # in t even at a pole; this pair never confers exact definedness.
    i,j,k,u,v=p
    n,d=(x[i],x[j])if u==3 else(atom(x[i],x[j],u),1)
    z=x[k]
    return ((n+d*z,d),(n-d*z,d),(n*z,d),(n,d*z),(d*z-n,d),(d*z,n))[v]

def _equality(a,r,s,p):
    # N/D == a*r/s. Return None for identity of cleared polynomials;
    # always intersect with the full signed exact domain.
    def poly(t):
        n,d=_uncancelled(p,(a,r*t,s*t))
        return s*n-a*r*d
    c=poly(0);b=(poly(1)-poly(-1))//2;h=poly(1)-c-b
    if not h and not b:return None if c==0 else frozenset()
    if not h:tops=(-c,);den=b
    else:
        delta=b*b-4*h*c
        if delta<0 or isqrt(delta)**2!=delta:return frozenset()
        tops=(-b+isqrt(delta),-b-isqrt(delta));den=2*h
    return frozenset(n//den for n in tops if n%den==0 and n//den>0)

@dataclass(frozen=True)
class Cell:
    t:int               # smallest member
    singleton:bool
    divisor:int         # gcd(t,a)
    distinct:bool
    def intersects(self,cap,a,r,s):
        return max(a,self.t*r,self.t*s)<=cap

@dataclass(frozen=True)
class Orbit:
    a:int
    r:int
    s:int
    plans:tuple
    domains:tuple
    equal:tuple
    cells:tuple
    special:frozenset
    def display(self,t):
        if type(t)is not int or t<=0:raise ValueError('positive integer coordinate')
        return self.a,t*self.r,t*self.s
    def winner(self,priority,t):
        self.display(t)
        return next((i for i in priority if self.domains[i].contains(t)),None)
    def correct_value(self,i,t):
        if i is None:return False
        return self.domains[i].contains(t)and(self.equal[i]is None or t in self.equal[i])
    def rows(self,scores,*,cap=None,distinct=False):
        if cap is not None and(type(cap)is not int or cap<1):raise ValueError('bad magnitude cap')
        if type(distinct)is not bool:raise ValueError('distinct must be bool')
        ids=ranking(scores,len(self.plans))
        out=[]
        for cell in self.cells:
            if distinct and not cell.distinct:continue
            if cap is not None and not cell.intersects(cap,self.a,self.r,self.s):continue
            t=cell.t;win=self.winner(ids,t)
            out.append((cell,win,self.correct_value(win,t)))
        return tuple(out)

def ranking(scores,n):
    # Explicit None means disabled path. Path order breaks exact score ties.
    if type(scores)not in (list,tuple)or len(scores)!=n:raise ValueError('score count')
    if any(v is not None and(type(v)not in (int,float)or(type(v)is float and not isfinite(v)))for v in scores):
        raise ValueError('non-finite or non-real score')
    return tuple(sorted((j for j,v in enumerate(scores)if v is not None),key=lambda j:(-scores[j],j)))

def partition(a,b,c,plans=PATHS):
    if any(type(v)is not int or not 1<=v<=999999 for v in(a,b,c)):
        raise ValueError('three positive six-digit-or-smaller integer magnitudes')
    if type(plans)not in (list,tuple)or any(type(p)is not tuple or len(p)!=5 or
       any(type(v)is not int for v in p)or sorted(p[:3])!=[0,1,2]or not 0<=p[3]<4 or not 0<=p[4]<6 for p in plans):
        raise ValueError('malformed chart')
    t=gcd(b,c);r,s=b//t,c//t
    domains=tuple(_domain(a,r,s,p)for p in plans)
    if any(d.m and a%d.m for d in domains):raise ArithmeticError('unaccounted periodic domain')
    equal=tuple(_equality(a,r,s,p)for p in plans)
    special={a//k for k in(r,s)if a%k==0}
    for d,roots in zip(domains,equal):
        special.update(d.points)
        if roots:special.update(roots)
    def cell(z,one):
        return Cell(z,one,gcd(z,a),len({a,r*z,s*z})==3)
    cells=[cell(z,True)for z in special]
    for h in divisors(a):
        # A class always survives deleting finitely many special points:
        # h + j*a is an infinite arithmetic progression in it.
        z=h
        while z in special or gcd(z,a)!=h:z+=h
        cells.append(cell(z,False))
    return Orbit(a,r,s,tuple(plans),domains,equal,tuple(sorted(cells,key=lambda x:x.t)),frozenset(special))
