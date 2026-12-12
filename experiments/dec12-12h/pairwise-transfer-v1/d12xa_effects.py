"""VM-Math candidate role features over shared, fixed rational landscapes.

These are mathematical INPUT features of candidate programs, not executable
answers and not a replacement for partial-integer validity. They require no
example values, source labels, training vocabulary, or benchmark metadata.
All finite probes use exact rationals. An observed sign is not a proof of
global monotonicity. Class consistency is checked exhaustively: if any two
equivalent paths have different probes, the offending feature is invalid.
"""
from itertools import permutations,product
from fractions import Fraction as Q
from functools import lru_cache
from collections import defaultdict
import d12xa_virtual_classes as V
from d12s_integer_plan_extended import key as physical_key,plans as physical_plans

def _run(p,h,z):
    if h is not None:z=z+(z[h] if h<2 else Q(h),)
    i,j,k,u,v=p
    def op(x,t,y):
        if t==0:return x+y
        if t==1:return x-y
        if t==2:return x*y
        if t==3:return x/y
        if t==4:return y-x
        return y/x
    return op(op(z[i],u,z[j]),v,z[k])

def _sign(a):
    return (min(a)>0,max(a)<0,min(a)<0<max(a),min(a)==max(a)==0)

def _feature(p,h):
    n=2 if h is not None else 3
    grid=(11,17,23)
    singles=[[]for i in range(n)]
    cross=[[[]for j in range(n)]for i in range(n)]
    for z in permutations(grid,n):
        cache={}
        def f(*indices):
            k=tuple(sorted(indices))
            if k not in cache:
                try:cache[k]=_run(p,h,tuple(Q(x+k.count(j))for j,x in enumerate(z)))
                except ZeroDivisionError:cache[k]=None
            return cache[k]
        if f()is None:continue
        once=[f(i)for i in range(n)]
        twice=[[f(i,j)for j in range(n)]for i in range(n)]
        if None in once or any(None in v for v in twice):continue
        for i in range(n):
            singles[i].append(once[i]-f())
            for j in range(n):cross[i][j].append(twice[i][j]-once[i]-once[j]+f())
    nodes=[];edges=[]
    for i,s in enumerate(singles):
        if not s:nodes.append((0,)*17)
        else:
            flat=len(set(s))==1
            nodes.append((*_sign(s),flat,*(flat and s[0]==q for q in (-2,-1,Q(-1,2),Q(1,2),1,2)),
                       all(x.denominator==1 for x in s),all(abs(x)<1 for x in s),*_sign(cross[i][i])))
        for j,t in enumerate(singles):
            if not s or i==j:edges.append((0,)*9)
            else:
                row=tuple(zip(s,t))
                edges.append((*_sign(cross[i][j]),all(a==b for a,b in row),all(a==-b for a,b in row),
                              all(abs(a)>abs(b)for a,b in row),all(a*b<0 for a,b in row),all(a*b>0 for a,b in row)))
    return tuple(nodes),tuple(edges)
@lru_cache(maxsize=2)
def _base(physical):
    table={};labels={}
    paths=[(None,p)for p in physical_plans(3)]if physical else product(V.FAMILIES,V.PLANS)
    for h,p in paths:
        key=physical_key(p)if physical else V.key(h,p)
        value=_feature(p,h)
        if labels.setdefault(key,value)!=value:raise ArithmeticError('role signature not class constant')
        table[h,p]=value
    return table
@lru_cache(maxsize=5)
def lookup(n):
    if type(n)is not int or not 2<=n<=6:raise ValueError('need 2..6 slots')
    if n==2:return _base(False)
    table={}
    # Compute only 144 three-role stencils; lift into the ordered n-slot view.
    base=_base(True)
    for p in physical_plans(n):
        order=sorted(p[:3]);index={s:i for i,s in enumerate(order)}
        sub=tuple(index[i]for i in p[:3])+p[3:]
        nodes,edges=base[None,sub]
        a=tuple(nodes[index[i]]if i in index else (0,)*17 for i in range(n))
        b=tuple(edges[index[i]*3+index[j]] if i in index and j in index else (0,)*9 for i,j in product(range(n),repeat=2))
        table[None,p]=(a,b)
    return table
def verify():
    stats={}
    for n in range(2,7):
        table=lookup(n);groups={};fuzzy=set();unsupported=0
        for (h,p),(a,b)in table.items():
            k=V.key(h,p)if n==2 else physical_key(p)
            if groups.setdefault(k,(a,b))!=(a,b):raise ArithmeticError('extended signature not class constant')
            assert len(a)==n and len(b)==n*n and all(len(x)==17 for x in a)and all(len(x)==9 for x in b)
            fuzzy.add((a,b));unsupported+=int(not any(map(any,a)))
            # Unit test with reversed physical input order; swap the copied slot as well.
            reverse=tuple(n-1-k if k<n else k for k in p[:3])+p[3:]
            h2=1-h if h in(0,1)else h
            x,y=table[h2,reverse]
            assert x==a[::-1] and y==b[::-1]
        stats[n]=dict(paths=len(table),classes=len(groups),signatures=len(fuzzy),unknown_paths=unsupported)
    a,b=lookup(2)[0,(0,2,1,0,1)]
    assert a[0][0] and a[0][10] and a[1][1] and a[1][6] and b[1][3] and b[1][7]
    a,b=lookup(3)[None,(0,1,2,2,0)]
    assert b[1][0] and b[2][3] and a[2][9]
    return stats
