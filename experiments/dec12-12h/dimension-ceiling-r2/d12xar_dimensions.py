"""Ideal dimension-only feasibility for three physical leaves.

Multiplicative quantities in a free abelian group. + and - demand equal
exponent vectors; multiplication adds them, division subtracts them.
No extra entity labels, scale conversion, offset units, or value checks.
A dimension vector is a tuple of signed integer exponents; None means
unconstrained, not dimensionless. The output is a fourth variable.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import permutations,product
from math import gcd,lcm

PLANS=tuple((*q,u,v)for q in permutations(range(3))for u,v in product(range(4),range(6)))

def _check(p):
    if type(p)is not tuple or len(p)!=5 or any(type(i)is not int for i in p)or sorted(p[:3])!=[0,1,2]or not 0<=p[3]<4 or not 0<=p[4]<6:raise ValueError('plan')
def _add(a,b,s):return tuple(x+s*y for x,y in zip(a,b,strict=True))
def _dot(a,b):return sum(x*y for x,y in zip(a,b,strict=True))
def _orient(a,b,op,calc):
    if op==4:return calc(b,a,1)
    if op==5:return calc(b,a,3)
    return calc(a,b,op)
def constraints(p):
    _check(p)
    basis=tuple(tuple(int(i==j)for j in range(4))for i in range(4))
    rows=[]
    def calc(a,b,op):
        if op in (0,1):
            rows.append(_add(a,b,-1));return a
        return _add(a,b,1 if op==2 else -1)
    i,j,k,u,v=p
    out=_orient(calc(basis[i],basis[j],u),basis[k],v,calc)
    rows.append(_add(out,basis[3],-1))
    return tuple(rows)

def rref(rows):
    m=[list(map(Fraction,row))for row in rows];lead=[]
    for j in range(4):
        k=len(lead)
        i=next((i for i in range(k,len(m))if m[i][j]),None)
        if i is None:continue
        m[i],m[k]=m[k],m[i]
        v=m[k][j];m[k]=[y/v for y in m[k]]
        for i in range(len(m)):
            if i!=k:m[i]=list(_add(m[i],m[k],-m[i][j]))
        lead.append(j)
    return tuple(tuple(r)for r in m[:len(lead)]),tuple(lead)

def kernel(rows):
    mat,pivots=rref(rows);columns=[]
    for j in range(4):
        if j in pivots:continue
        z=[Fraction(int(i==j))for i in range(4)]
        for row,i in zip(mat,pivots,strict=True):z[i]=-row[j]
        scale=lcm(*(a.denominator for a in z))
        column=tuple(int(a*scale)for a in z)
        if any(_dot(r,column)for r in rows):raise ArithmeticError('invalid kernel vector')
        columns.append(column)
    return tuple(columns)

def assignment(p):
    # Each column supplies one independent, abstract unit axis.
    return tuple(zip(*kernel(constraints(p)),strict=True))

def allows(p,values):
    _check(p)
    if type(values)is not tuple or len(values)!=4 or any(type(x)is not tuple or any(type(a)is not int for a in x)for x in values if x is not None):
        raise ValueError('expected four exact dimension vectors or None')
    if len({len(x)for x in values if x is not None})>1:raise ValueError('axes mismatch')
    conflict=object()
    def calc(a,b,op):
        if a is conflict or b is conflict:return conflict
        if op in (0,1):
            if a is None:return b
            if b is None:return a
            return a if a==b else conflict
        if a is None or b is None:return None
        return _add(a,b,1 if op==2 else -1)
    i,j,k,u,v=p
    result=_orient(calc(values[i],values[j],u),values[k],v,calc)
    return result is not conflict and (values[3]is None or result is None or values[3]==result)

@lru_cache(1)
def atlas():
    rows=[constraints(p)for p in PLANS]
    bases=[kernel(r)for r in rows]
    return tuple(tuple(all(_dot(v,w)==0 for v in c for w in b)for c in rows)for b in bases)

def obstructed(p,q):
    """True if every assignment allowing p necessarily also allows q."""
    _check(p);_check(q)
    return atlas()[PLANS.index(p)][PLANS.index(q)]
