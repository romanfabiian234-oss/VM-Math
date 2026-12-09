"""Exact rational sum-of-squares checks on admitted authored quadratic inequalities."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_polynomial_v313 import canonical,mul,add,sig
from audit_metamath_sign_v314 import problem,certify
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic

def matrix(p,n):
    m=[[Q(0) for _ in range(n+1)] for _ in range(n+1)]
    for ex,c in p.items():
        if sum(ex)>2:raise ValueError('nonquadratic')
        ix=[i for i,e in enumerate(ex) for _ in range(e)]
        ix.extend([n]*(2-len(ix)))
        i,j=ix
        if i==j:m[i][i]+=c
        else:m[i][j]+=Q(c,2);m[j][i]+=Q(c,2)
    return m
def decompose(m):
    b=[list(v) for v in m];n=len(b);ix=set(range(n));terms=[]
    while ix:
        if any(b[i][i]<0 for i in ix):return None
        pos=[i for i in ix if b[i][i]>0]
        if not pos:
            if any(b[i][j] for i in ix for j in ix):return None
            break
        q=min(pos);d=b[q][q]
        a=tuple(b[q][i]/d if i in ix else Q(0) for i in range(n))
        terms.append((d,a))
        ix.remove(q)
        for i in ix:
            for j in ix:b[i][j]-=d*a[i]*a[j]
    back=[[sum(w*a[i]*a[j] for w,a in terms) for j in range(n)] for i in range(n)]
    assert back==m and all(w>0 for w,_ in terms)
    return terms
def inconsistent(ls,n):
    v=[list(x) for x in ls];i=0
    for j in range(n):
        k=next((k for k in range(i,len(v)) if v[k][j]),None)
        if k is None:continue
        v[i],v[k]=v[k],v[i];w=v[i][j]
        v[i]=[x/w for x in v[i]]
        for k in range(len(v)):
            if k==i or not v[k][j]:continue
            c=v[k][j];v[k]=[x-c*y for x,y in zip(v[k],v[i])]
        i+=1
    return any(not any(r[:-1]) and r[-1]!=0 for r in v)
def signs(p,n):
    m=matrix(p,n);terms=decompose(m)
    if terms is None:return 'unknown',0
    if inconsistent([a for w,a in terms],n):return 'positive',len(terms)
    return ('nonnegative' if terms else 'zero'),len(terms)
def evaluate(p,n,strict):
    q,k=signs(p,n)
    if q=='positive' or not strict and q in ('nonnegative','zero'):return 'certified',k
    neg=Counter({i:-x for i,x in p.items()})
    u,d=signs(neg,n)
    if u=='positive' or strict and u in ('nonnegative','zero'):return 'refuted',d
    return 'unknown',0
def audit(p):
    t=Counter();spl=defaultdict(Counter);shapes=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        es=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=problem(g,es)
        if not q:return
        v,s,_,a,b,st=q
        try:r=add(canonical(b,v),canonical(a,v),-1)
        except ValueError:return
        if max((sum(x) for x in r),default=0)!=2:return
        t['quadratic candidates']+=1
        base=certify(q);state,k=evaluate(r,len(v),st)
        rev,_=evaluate(Counter({i:-x for i,x in r.items()}),len(v),st)
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:t['author proof '+str(e)]+=1;return
        bucket='fit' if int(H(n)[:6],16)%2==0 else 'held';u=spl[bucket]
        u['roots']+=1;u['sign '+base]+=1;u['squares '+state]+=1
        u['new squares-only certificate']+=state=='certified' and base!='certified'
        u['sign-only certificate']+=base=='certified' and state!='certified'
        u['strict authored']+=st;u['reverse refuted by squares']+=rev=='refuted'
        if state=='certified':
            u['square terms total']+=k;shapes[bucket].add((sig(a,b),len(v),st))
    z=read(p,inspector=go)
    return dict(scope='reconstructed rational affine-square sums and exact zero feasibility, separate author proof replay',
       counts=dict(t),splits={k:dict(v) for k,v in spl.items()},distinct={k:len(v) for k,v in shapes.items()},
       held_distinct_excluding_fit=len(shapes['held']-shapes['fit']),source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    p=Counter({(2,0):1,(1,1):-2,(0,2):1})
    assert evaluate(p,2,False)==('certified',1) and evaluate(p,2,True)[0]=='unknown'
    p[(0,0)]=1
    assert evaluate(p,2,True)==('certified',2)
    a=Counter({(2,):2,(1,):-2,(0,):1})
    assert evaluate(a,1,True)[0]=='certified'
    assert evaluate(Counter({(1,1):1}),2,False)[0]=='unknown'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
