"""Integer feasibility screen for two simultaneous ledger constraints."""
from math import gcd

from ledger_bounds import LedgerResult
from ledger_joint import joint


def bezout(a,b):
    """Non-negative gcd and signed coefficients x,y with ax+by=gcd."""
    x,y,u,v=1,0,0,1
    p,q=abs(a),abs(b)
    while q:
        k,r=divmod(p,q)
        p,q=q,r
        x,u=u,x-k*u
        y,v=v,y-k*v
    return p,x if a>=0 else -x,y if b>=0 else -y


def possible_lattice(weights, observed):
    """Necessary condition only: ignore binary bounds, but keep integrality."""
    rows=tuple(weights)
    x,y=observed
    if any(type(v) is not int for v in (x,y)) or any(
        type(a) is not int or type(b) is not int for a,b in rows):
        raise ValueError("integer contributions and observation required")
    g=h=0
    for a,b in rows:
        if not a:
            continue
        new,i,j=bezout(g,a)
        g,h=new,i*h+j*b
    if not g:
        d=0
        for _,b in rows:
            d=gcd(d,b)
        return x==0 and (y%d==0 if d else y==0)
    q,r=divmod(x,g)
    if r:
        return False
    d=0
    for a,b in rows:
        d=gcd(d,b-(a//g)*h)
    rest=y-q*h
    return rest%d==0 if d else rest==0


def screened_joint(weights, observed, *, base=0, budget=4096, max_branches=1_000_000):
    data=tuple(weights)
    if type(base) is not int or any(type(x) is not int or x<1 for x in (budget,max_branches)):
        raise ValueError("integer base and positive budgets required")
    if not possible_lattice(((a,b) for a,b,_ in data),observed):
        if any(type(c) is not int for _,_,c in data):
            raise ValueError("integer contributions required")
        return LedgerResult('inconsistent',None,0,0)
    return joint(data,observed,base=base,budget=budget,max_branches=max_branches)
