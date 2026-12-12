"""A least simultaneous legal witness for every domain in the 144-path chart.

Every independently enabled score is fixed, finite, with ties broken by
the lowest path index. None means disabled. The decoder permits negative
intermediates and outputs. Distinct positive integer slots, magnitude cap
at least 22. Not a result on arbitrary probability mixtures.
"""
from functools import lru_cache
from math import isfinite
import d12xar_least_core as K

def _witness(d):
    if d==K.T:return (4,6,11)
    if d[0]in ('pair','nested'):
        _,i,j=d
        v=(2,4,7)if d[0]=='pair'else(3,6,8)
        order=(i,j,3-i-j)
    else:
        k=d[-1]
        if d[0]=='sumdiff':
            v={(0,3):(7,5,9),(0,5):(22,4,7),(1,3):(3,5,11),(1,5):(10,7,8)}[d[1:3]]
        else:v={'into_product':(6,4,9),'product_into':(20,2,5)}[d[0]]
        order=(k,)+tuple(i for i in range(3)if i!=k)
    return tuple(v[order.index(i)]for i in range(3))

@lru_cache(1)
def basis():
    witness={d:_witness(d)for d in K.UNIQUE}
    K.check(witness)
    return tuple(witness[d]for d in K.UNIQUE)

def _priority(scores):
    if type(scores)not in(list,tuple)or len(scores)!=144:raise ValueError('expected 144 scores')
    if any(v is not None and type(v)is not int and not(type(v)is float and isfinite(v))for v in scores):
        raise ValueError('finite built-in score or None required')
    return tuple(sorted((i for i,v in enumerate(scores)if v is not None),key=lambda i:(-scores[i],i)))

@lru_cache(1)
def closures():
    basis()
    return tuple(K.implied(d)for d in K.UNIQUE)

def outcomes(scores):
    """Map each attainable path to its own least witness.

    A None key denotes no legal enabled path at some point. No numeric
    values are being compared. Returns all, not merely sampled, outcomes.
    """
    order=_priority(scores)
    winners={}
    for d,x,active in zip(K.UNIQUE,basis(),closures(),strict=True):
        i=next((i for i in order if K.DOM[i]in active),None)
        if (i is None and d==K.T)or(i is not None and K.DOM[i]==d):
            winners[i]=x
    return winners

def blocker(scores,i):
    """Return a higher-priority path implied by i, or None if i can win."""
    order=_priority(scores)
    if type(i)is not int or not 0<=i<144 or scores[i]is None:raise ValueError('enabled path required')
    implied=closures()[K.UNIQUE.index(K.DOM[i])]
    return next((j for j in order[:order.index(i)]if K.DOM[j]in implied),None)

def separating_priorities(d):
    """D's representative wins precisely at inclusion-minimal D-worlds."""
    if d not in K.UNIQUE:raise ValueError('domain identifier')
    i=K.DOM.index(d)
    return i,tuple(1 if j==i else(0 if v in K.implied(d)else 2)for j,v in enumerate(K.DOM))
