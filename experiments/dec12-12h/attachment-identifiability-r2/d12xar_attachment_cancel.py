"""One conservative normalization of already-collected exact guards.

Does NOT change the arithmetic DAG, integer coefficients, previously
required nonzero variables, or observations. No license to drop a hidden
exact-division precondition.
"""
from collections import Counter
from itertools import product
from d12xar_attachment_guard import contract,certifies
from d12xar_attachment_core import execute

def normalized(key):
    a,b,(nz,gs)=key
    out=set()
    for numerator,denominator in gs:
        if len(denominator)==1 and abs(denominator[0][1])==1:
            # Both factors known nonzero even when they occur repeatedly.
            if not set(denominator[0][0])<=nz:raise ValueError('missing guard')
            common=Counter(denominator[0][0])
            for m,v in numerator:common &= Counter(m)
            def strip(p):
                return tuple(sorted((tuple(sorted((Counter(m)-common).elements())),v)for m,v in p))
            numerator,denominator=strip(numerator),strip(denominator)
        out.add((numerator,denominator))
    return a,b,(nz,frozenset(out))

def same(p,q):
    return certifies(p,q) or certifies(normalized(p),normalized(q))

def regression():
    # a*b, ab*c, abc/(ab)=t, then c/d or t/d. Keep the obligation ab!=0.
    ops=(2,2,3,3,0)
    words=((0,1,4,2,5,4,2,3,7,6),(0,1,4,2,5,4,6,3,7,2),(0,1,4,2,5,4,6,3,7,6))
    keys=[contract(4,ops,w) for w in words]
    for a,b in product(keys,repeat=2):assert same(a,b)
    # The bare c/d+c formula does not require a,b nonzero.
    short=contract(4,(3,0),(2,3,4,2))
    assert all(not same(k,short)for k in keys)
    hits=0;cuts=0
    for x in product(range(-3,4),repeat=4):
        a,b,c,d=x
        y=(c//d)+c if a and b and d and c%d==0 else None
        for w in words:
            assert execute(x,ops,w)[0]==y
            hits+=1
        if execute(x,(3,0),(2,3,4,2))[0]!=y:cuts+=1
    assert cuts
    return dict(guarded_calls=hits,unconditional_counterexamples=cuts)
if __name__=='__main__':print(regression())
