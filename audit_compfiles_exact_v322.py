"""Conservative exact scalar comparison certificates for independent contest declarations."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from audit_compfiles_source_v321 import PIN,rows,SKIP
from audit_leandojo_substitution_v288 import binder_chunks,parse
from audit_metamath_polynomial_v313 import add,mul
from audit_metamath_affine_cone_v316 import cert,opposite,negrow
from audit_metamath_quadratic_v318 import evaluate
from audit_metamath_sign_v314 import cone,normalize
from experiment_queue import atomic
REL={'=','≤','<','≥','>'}
def rel(s):
    if not isinstance(s,tuple) or s[0] not in REL:raise ValueError('single comparison')
    op,a,b=s
    return (('≤' if op=='≥' else '<'),b,a) if op in ('≥','>') else (op,a,b)
def eligible(s):
    bs,goal=binder_chunks(s)
    vs={};claims=[]
    for typ,row in bs:
        if typ!='(' or ':' not in row:raise ValueError('not explicit binder')
        l,r=row.split(':',1);l=l.split();r=r.strip()
        if not l or any(not a.isascii() or not a.isalpha() for a in l):raise ValueError('binder')
        if r in ('ℝ','ℚ'):
            if len(vs)>4 or any(a in vs for a in l):raise ValueError('variable count')
            for a in l:vs[a]=r
        else:
            if len(l)!=1:raise ValueError('hypothesis type')
            claims.append(rel(parse(r)))
    if not 1<=len(vs)<=5 or len(set(vs.values()))!=1:raise ValueError('one explicit scalar field')
    z=parse(goal)
    while isinstance(z,tuple) and z[0]=='→':
        claims.append(rel(z[1]));z=z[2]
    return tuple(sorted(vs)),claims,rel(z)
def poly(x,u):
    m=(0,)*len(u)
    if isinstance(x,str):
        if x.isdecimal():return Counter({m:F(int(x))}) if int(x) else Counter()
        if x in u:return Counter({tuple(int(x==q) for q in u):F(1)})
        raise ValueError('unknown atom')
    op,*a=x
    if len(a)!=2 and op!='-':raise ValueError('bad operation')
    A=poly(a[0],u)
    if len(a)==1:return add({},A,-1)
    if op=='^':
        if not isinstance(a[1],str) or not a[1].isdecimal() or int(a[1])>6:raise ValueError('exponent')
        r=Counter({m:F(1)})
        for i in range(int(a[1])):r=mul(r,A)
        return r
    B=poly(a[1],u)
    if op in ('+','-'):return add(A,B,1 if op=='+' else -1)
    if op=='*':return mul(A,B)
    if op=='/' and set(B)=={m} and B[m]:return Counter({k:v/B[m] for k,v in A.items()})
    raise ValueError('nonpolynomial')
def vector(p):
    n=len(next(iter(p))) if p else None
    if n is None:raise ValueError('empty poly needs length')
    if any(sum(k)>1 for k in p):raise ValueError('nonaffine')
    a=[p[tuple(int(i==j) for i in range(n))] for j in range(n)]+[p[(0,)*n]]
    d=lcm(*(F(x).denominator for x in a))
    return tuple(int(d*x) for x in a)
def encode(q):
    v,a,g=q
    def diff(x):
        o,l,r=x
        return o,add(poly(r,v),poly(l,v),-1)
    base=[diff(x) for x in a];t=diff(g)
    return base,t
def decide(q):
    v,raw,g=q
    prem,(o,t)=encode(q)
    if o=='=':
        if not t:return 'polynomial identity'
        return 'unknown'
    st=o=='<';u=tuple('unknown' for _ in v)
    d={a:set() for a in v}
    for op,a,b in raw:
        if a=='0' and isinstance(b,str) and b in d and op in ('<','≤'):d[b].add('positive' if op=='<' else 'nonnegative')
        if b=='0' and isinstance(a,str) and a in d and op in ('<','≤'):d[a].add('negative' if op=='<' else 'nonpositive')
    from audit_metamath_sign_v314 import signcodes
    cs=signcodes(v,d);s=cone(normalize(t,cs),cs)
    if s=='positive' or not st and s in ('nonnegative','zero'):return 'explicit sign cone'
    if max((sum(x) for x in t),default=0)<=2 and evaluate(t,len(v),st)[0]=='certified':
        return 'rational squares'
    try:
        pre=[]
        for k,q in prem:
            a=(vector(q) if q else (0,)*(len(v)+1),k=='<');pre.append(a)
            if k=='=':pre.append(negrow(a))
        if pre and cert(pre)[0]=='feasible real relaxation' and cert([*pre,opposite((vector(t),st))])[0]=='certified':
            return 'affine certificate'
    except ValueError:
        pass
    return 'unknown'
def audit(p):
    c=Counter();by=defaultdict(Counter)
    for n,f,t,s,proof,attr in rows(p):
        if not t&{'Inequality','Algebra'} or f=='imo' or attr or SKIP.search(proof):continue
        c['candidate solution text']+=1
        try:q=eligible(s)
        except (ValueError,IndexError):continue
        c['typed scalar comparison parsed']+=1
        try:r=decide(q)
        except (ValueError,ArithmeticError):c['arithmetic scope abstention']+=1;continue
        c[r]+=1;by[f][r]+=1
    return dict(scope='independent authored contest formal statements, exact restricted certificates; Lean solution NOT executed or claimed verified',
       counts=dict(c),sources={k:dict(c) for k,c in by.items()},source_sha256=PIN,fit_admitted=False)
def check():
    q=eligible('(A B : ℝ) (h : A < B) : A + 1 < B + 1')
    assert decide(q)=='affine certificate'
    q=eligible('(A B : ℝ) : 0 ≤ (A - B)^2')
    assert decide(q)=='rational squares'
    q=eligible('(A : ℚ) (h : 0 ≤ A) : A / 3 ≤ A / 2')
    assert decide(q)=='explicit sign cone'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
