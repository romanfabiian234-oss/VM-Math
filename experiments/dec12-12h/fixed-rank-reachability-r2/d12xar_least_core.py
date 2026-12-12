"""Reachability of exact path indices under fixed signed three-slot priorities.
Positive, pairwise-distinct integer slots. The proof is in the witnesses:
absence of a bounded search result alone never proves infeasibility.
"""
from itertools import permutations,product
from collections import Counter
from math import isfinite

PLANS=tuple((*ijk,u,v)for ijk in permutations(range(3))for u,v in product(range(4),range(6)))
T=('all',)
def domain(p):
    i,j,k,u,v=p
    if u==3:
        if v==3:return ('product_into',i) # j*k | i
        if v==5:return ('nested',j,i)      # j | i AND i | j*k
        return ('pair',j,i)                # j | i
    if v not in (3,5):return T
    if u==2:return ('into_product' if v==3 else 'product_into',k)
    return ('sumdiff',u,v,k)              # k | (i +/- j), or reverse

DOM=tuple(domain(p)for p in PLANS)
UNIQUE=tuple(dict.fromkeys(DOM))
def implied(d):
    out={d,T}
    if d[0]=='pair':out.add(('into_product',d[1]))
    if d[0]=='product_into':
        for i in range(3):
            if i!=d[1]:out.update(implied(('pair',i,d[1])))
    if d[0]=='nested':
        out.update(implied(('pair',d[1],d[2])))
        out.add(('into_product',d[2]))
    return frozenset(out)

def active(d,x):
    if d==T:return True
    typ,i,*rest=d
    if typ=='pair':return x[rest[0]]%x[i]==0
    if typ=='nested':
        j=rest[0]
        return x[j]%x[i]==0 and (x[i]*x[3-i-j])%x[j]==0
    if typ=='sumdiff':
        v,k=rest
        a,b=(x[j]for j in range(3)if j!=k)
        m=a+b if i==0 else a-b
        return m%x[k]==0 if v==3 else m!=0 and x[k]%m==0
    a,b=(x[j]for j in range(3)if j!=i)
    return (a*b)%x[i]==0 if typ=='into_product' else x[i]%(a*b)==0

def exact(p,x):
    def op(a,b,k):
        if k==0:return a+b
        if k==1:return a-b
        if k==2:return a*b
        return a//b if b and a%b==0 else None
    i,j,k,u,v=p
    h=op(x[i],x[j],u)
    if h is None:return None
    return op(h,x[k],v)if v<4 else op(x[k],h,1 if v==4 else 3)

def sets_at(x):
    return frozenset(d for d in UNIQUE if active(d,x))

def discover(limit):
    # Fresh discovery. Ordering by maximum magnitude gives a short
    # checkable certificate; correctness never assumes search completeness.
    wanted={implied(d):d for d in UNIQUE};found={}
    if len(wanted)!=len(UNIQUE):raise ValueError('non-distinct lower bounds')
    for h in range(3,limit+1):
        for i in range(1,h):
            for j in range(i+1,h):
                for x in permutations((i,j,h)):
                    key=sets_at(x)
                    if key in wanted:found[wanted.pop(key)]=x
        if not wanted:break
    return found,tuple(wanted.values())

def check(found):
    if len(PLANS)!=144 or len(UNIQUE)!=31 or set(found)!=set(UNIQUE):raise ValueError('incomplete certificates')
    for d,x in found.items():
        if type(x)not in (list,tuple)or len(x)!=3 or any(type(t)is not int or not 1<=t<=999999 for t in x)or len(set(x))!=3:
            raise ValueError('malformed witness')
        # Check simultaneous avoidance including every alias at once.
        realized=implied(d)
        if sets_at(x)!=realized or any((exact(p,x)is not None)!=(domain(p)in realized)for p in PLANS):
            raise ValueError('not a least witness')
    if len(set(map(implied,UNIQUE)))!=31:raise ValueError('unidentified domains')
    return True
