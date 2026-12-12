"""Exact expert vs opponent matrix game, one fixed target path.
Compare this margin across ALL eligible target aliases. This is an oracle,
not a trained scoring function or an IEEE arithmetic guarantee.
"""
from fractions import Fraction
from math import gcd

def check(table,w,y):
    # table[j][k] = reference score minus wrong opponent j under expert k
    # (all multiplied by one common positive power of two).
    n=len(next(iter(table.values())))
    if (len(w)!=n or not w or not y or not all(type(u)is int and u>=0 for u in w)
        or sum(w)==0 or not all(type(j)is int and j in table and type(v)is int and v>0 for j,v in y.items())):
        raise ValueError('invalid simplex strategy')
    primal=min(sum(a*b for a,b in zip(row,w,strict=True))for row in table.values())
    dual=max(sum(v*table[j][k]for j,v in y.items())for k in range(n))
    if primal*sum(y.values())!=dual*sum(w):raise ArithmeticError('nonoptimal strategies')
    return Fraction(primal,sum(w))
def optimum(table):
    # Shift by a constant so the positive LP objective t is bounded
    # and strictly increasing with whole weight scale. At any optimum
    # sum(weights)=1 and t=shift+true margin. The opponent mass sums to 1.
    if type(table)is not dict or not table:raise ValueError('empty game')
    p=len(next(iter(table.values())))
    if not p or any(type(j)is not int or len(row)!=p or any(type(x)is not int for x in row)for j,row in table.items()):
        raise ValueError('expected rectangular integer game')
    shift=1+max(abs(x)for row in table.values()for x in row)
    n=p+1;ids=list(table)
    A=[[-(x+shift)for x in row]+[1,0]for row in table.values()]+[[1]*p+[0,1]]
    N=list(range(n));M=list(range(n,n+len(A)))
    c=[0]*p+[1,0];den=1;steps=0
    while True:
        entrants=[k for k,z in enumerate(c[:-1])if z>0]
        if not entrants:break
        e=min(entrants,key=N.__getitem__);l=None
        for j,row in enumerate(A):
            if row[e]<=0:continue
            if l is None or (row[-1]*A[l][e],M[j])<(A[l][-1]*row[e],M[l]):l=j
        if l is None:raise ArithmeticError('unexpectedly unbounded')
        pivot=A[l];a=pivot[e]
        for j,row in enumerate(A):
            if j==l:continue
            z=row[e];q=[(r*a-z*v)//den for r,v in zip(row,pivot)]
            q[e]=-z;A[j]=q
        z=c[e]
        c=[(x*a-z*v)//den for x,v in zip(c[:-1],pivot[:-1])]+[(c[-1]*a+z*pivot[-1])//den]
        c[e]=-z;pivot[e]=den;den=a;N[e],M[l]=M[l],N[e];steps+=1
    w=[0]*p
    for col,row in zip(M,A):
        if col<p:w[col]=row[-1]
    y={ids[q-n]:-c[k]for k,q in enumerate(N)if n<=q<n+len(ids)and c[k]}
    assert sum(w)==den==sum(y.values())and len(y)<=p
    g=gcd(*w);w=tuple(x//g for x in w)
    h=gcd(*y.values());y={j:t//h for j,t in y.items()}
    result=check(table,w,y)
    if result!=Fraction(c[-1],den)-shift:raise ArithmeticError('dictionary mismatch')
    return result,dict(w=w,y=y,steps=steps)
def all_aliases(mat,good,eligible):
    wrong=sorted(set(eligible)-set(good))
    if not set(good)<=set(eligible)or not good or not wrong:raise ValueError('need targets and opponents')
    values={}
    for i in sorted(set(good)):
        table={j:tuple(u-v for u,v in zip(mat[i],mat[j],strict=True))for j in wrong}
        values[i]=optimum(table)
    j=max(values,key=lambda i:(values[i][0],-i))
    return j,values[j][0],{i:v for i,(_,v)in values.items()}
