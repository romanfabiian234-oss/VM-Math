"""Exact finite signatures for the signed two-step three-variable chart.

An observation is the signed integer result or None when a division fails.
The witnesses use *ordered*, strictly positive, pairwise distinct integers.
See LAURENT.md for the argument excluding three fixed probes for all 80
classes. The numerical bounds below are not inferred from a grid search.
"""
import json,math
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations,permutations
from functools import lru_cache
import d12xar_laurent_reader as R
B=R.B;L=R.L
CYCLIC=((2,4,8),(4,8,2),(8,2,4))
WORLDS=CYCLIC+((1,6,2),(2,1,6))
def direct(p,x):
    i,j,k,u,v=p
    def apply(a,b,t):
        if t==0:return a+b
        if t==1:return a-b
        if t==2:return a*b
        if t==3:
            if b:
                q=Fraction(a,b)
                if q.denominator==1:return q.numerator
            return None
        raise ValueError(t)
    a=apply(x[i],x[j],u)
    if a is None:return None
    return apply(a,x[k],v)if v<4 else apply(x[k],a,1 if v==4 else 3)
def group(j,k,i):
    return ((j,k,i,2,3),(j,i,k,3,2),(k,i,j,3,2),(i,k,j,3,5),(i,j,k,3,5))
def obligations():
    allrows=set()
    reciprocal=[]
    for i in range(3):
        j,k=[p for p in range(3)if p!=i]
        family=group(j,k,i)
        assert len({B.ext.key(p)for p in family})==5
        assert len({B.ext.rational_key(p)for p in family})==1
        allrows.update(B.ext.key(p)for p in family)
        reciprocal.append(B.ext.key((j,k,i,2,5)))
    assert len(set(reciprocal))==3 and len(allrows)==15
    pairs=set()
    for i,j,k in permutations(range(3)):
        p,q=(i,j,k,3,1),(i,j,k,3,4)
        a,b=B.ext.key(p),B.ext.key(q)
        assert a!=b
        pairs.add(frozenset([a,b]))
    assert len(pairs)==6
    return dict(colliding_classes=len(allrows),reciprocals=len(reciprocal),orientation_tests=len(pairs))
def response():
    signatures={};reverse={};codes=defaultdict(set)
    for p in B.lattice(3):
        obs=tuple(direct(p,x)for x in WORLDS)
        assert obs==tuple(B.runplan(x,p)for x in WORLDS)
        f=B.ext.key(p);r=B.ext.rational_key(p)
        assert signatures.setdefault(f,obs)==obs
        assert reverse.setdefault(obs,f)==f
        codes[r].add(tuple(int(a is not None)for a in obs[:3]))
    assert len(signatures)==len(reverse)==80
    assert all(min(x)>0 and len(set(x))==3 for x in WORLDS)
    assert Counter(map(len,codes.values()))=={1:65,5:3}
    return dict(programs=len(B.lattice(3)),functions=len(signatures),worlds=WORLDS,
       cyclic_classes=len({s[:3]for s in signatures.values()}),
       five_way_codes=[sorted(s)for s in codes.values()if len(s)==5])
def loss_basis(n,kind):
    C,m=R.chart(n,kind)
    by_design=Counter()
    for ids in B.eqs(n).values():
        codes={tuple(C[:,i].nonzero().flatten().tolist())for i in ids}
        assert len(codes)==1
        label=next(iter(codes));assert len(label)==7
        by_design[label]+=1
        for j in ids:assert math.isclose(float(m[j]),math.log(len(ids)),abs_tol=1.e-6)
    return dict(layout=kind,n=n,pattern_multiplicities=Counter(by_design.values()))
def verify():
    if not __debug__:raise RuntimeError('assertions must be enabled')
    R.H.J.setup()
    return dict(obligations=obligations(),fingerprint=response(),
       catalogue=[L.verify(n)for n in range(3,7)],
       losses=[loss_basis(n,layout)for n in range(3,7)for layout in ('law','duplicate')])
if __name__=='__main__':print(json.dumps(verify(),indent=2,sort_keys=True))
