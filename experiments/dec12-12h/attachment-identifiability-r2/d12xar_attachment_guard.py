"""Sufficient proof for two exact signed terminal functions.

All operations on fixed, connected, ordered DAGs. No intended-language
interpretation, nonnegative-intermediate claims, or resource-unbounded input.
"""
from collections import Counter
from d12xar_attachment_dims_core import systems

ONE=(((),1),)
def poly(c):
    if len(c)>4096:raise ValueError('term cap')
    return tuple(sorted((k,v)for k,v in c.items()if v))
def add(a,b,sign):
    c=Counter(dict(a))
    for m,v in b:c[m]+=sign*v
    return poly(c)
def mul(a,b):
    if len(a)*len(b)>100000:raise ValueError('product cap')
    c=Counter()
    for m,v in a:
        for n,u in b:c[tuple(sorted(m+n))]+=v*u
    return poly(c)

def divides(d,e):
    """Sufficient polynomial divisibility: unit-coefficient monomials."""
    return (len(d)==len(e)==1 and abs(d[0][1])==abs(e[0][1])==1
            and Counter(d[0][0])<=Counter(e[0][0]))

def reduce_obligations(pairs):
    """Canonical sufficient conditions; no rational division shortcuts."""
    nz=set();general=set()
    for numerator,denominator in set(pairs):
        if not denominator:raise ValueError('identically zero denominator')
        mono=len(denominator)==1 and abs(denominator[0][1])==1
        if mono:
            mask=Counter(denominator[0][0])
            nz.update(mask)
            # Integer polynomial multiple, INCLUDING N=0. Nonzero
            # denominator remains an obligation even in this case.
            if all(mask<=Counter(m)for m,v in numerator):continue
        general.add((numerator,denominator))
    # Only remove strict divisors of a larger retained denominator or
    # a chain ending at one. Equal monomials up to sign stay as-is.
    def stronger(n,d):
        return any(n==v and divides(d,e)and not divides(e,d) for v,e in general)
    return frozenset(nz),frozenset((n,d)for n,d in general if not stronger(n,d))

def contract(n,ops,seq):
    systems(n,ops,seq)  # validates live, ordered references and opcodes
    vals=[((((j,),1),),ONE)for j in range(n)]
    constraints=[]
    for t,k in enumerate(ops):
        (a,b),(c,d)=[vals[j]for j in seq[2*t:2*t+2]]
        if k<2:u,v=add(mul(a,d),mul(b,c),1 if k==0 else -1),mul(b,d)
        elif k==2:u,v=mul(a,c),mul(b,d)
        else:
            # (a/b)/(c/d) has value (ad)/(bc), but only after all
            # prior constraints AND b*c != 0 and b*c divides a*d.
            u,v=mul(a,d),mul(b,c)
            constraints.append((u,v))
        vals.append((u,v))
    return (*vals[-1],reduce_obligations(constraints))

def certifies(left,right):
    """False means no proof here, not inequivalence."""
    a,b,g=left;c,d,h=right
    return g==h and mul(a,d)==mul(b,c)

def regression():
    from itertools import product
    from d12xar_attachment_core import execute
    # No data-derived labels or numerals. Synthetic cases use slots only.
    pairs=[
        # Different exact guards for the same rational function.
        (3,(2,3),(0,1,3,2),(3,2),(0,2,3,1),False),
        # (a/b)/c versus (a/c)/b.
        (3,(3,3),(0,1,3,2),(3,3),(0,2,3,1),True),
        # The quotient a/a is NOT a total integer constant; either pole matters.
        (3,(3,2),(0,0,3,2),(3,2),(1,1,3,2),False),
        # A canceled denominator multiplied back, with the same guard.
        (3,(3,2,0),(0,1,3,1,4,4),(3,2,0),(0,1,3,1,4,0),True),
        # Same rational function where both defined; dropping a/b fails.
        (3,(3,2),(0,1,3,1),(0,1),(0,1,3,1),False),
        # Same value but different zero denominators in 0/x.
        (3,(1,3),(0,0,3,1),(1,3),(0,0,3,2),False),
        # Reassociation of repeated sums with a common denominator.
        (3,(0,1,3),(0,1,3,0,4,2),(3,),(1,2),True)]
    checks=0
    for n,u,p,v,q,match in pairs:
        assert certifies(contract(n,u,p),contract(n,v,q))==match
        equal=True
        for x in product(range(-3,4),repeat=n):
            equal &= execute(x,u,p)[0]==execute(x,v,q)[0]
            checks+=1
        assert bool(equal)==match
    return checks
if __name__=='__main__':print(regression())
