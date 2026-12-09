"""Exact linear real implication and checked nonnegative combination witness."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import gcd
from functools import reduce
from itertools import product
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_numeric_v312 import atom
from audit_metamath_polynomial_v313 import unparen,split,add,canonical,counts,sig
from audit_metamath_sign_v314 import DOM,var
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
OPS=('<','<_','=')
def parse_rel(s,v):
    s=unparen(s)
    for o in OPS:
        if (r:=split(s,o)) is not None:
            p,i=atom(r[0],variables=v);q,j=atom(r[1],variables=v)
            if i!=len(r[0]) or j!=len(r[1]):raise ValueError('partial relation')
            return (o,p,q)
    raise ValueError('scope relation')
def task(g,essential,*,domain_map=False):
    if not g or g[0]!='|-' or len(g)>180:return
    ps=[x[1:] for x in essential if x and x[0]=='|-'];cur=unparen(g[1:])
    if len(ps)!=len(essential):return
    while (r:=split(cur,'->')) is not None:
        ps.append(r[0]);cur=unparen(r[1])
        if len(ps)>12:return
    def conjunct(x):
        z=unparen(x);y=split(z,'/\\')
        if y:return (*conjunct(y[0]),*conjunct(y[1]))
        return (z,)
    a=[x for z in ps for x in conjunct(z)]
    x={};cond=[]
    for h in a:
        if len(h)==3 and h[1]=='e.' and var(h[0]) and h[2] in DOM:x.setdefault(h[0],set()).add(h[2])
        else:cond.append(h)
    if not 1<=len(x)<=5:return
    vs=tuple(sorted(x));dom=[]
    for v,k in x.items():
        if k&{'NN','NN0'}:dom.append(('<_',0,v))
    try:goal=parse_rel(cur,vs);known=tuple(parse_rel(x,vs) for x in cond)
    except ValueError:return
    if not known or goal[0]=='=' or len(known)+len(dom)>11:return
    result=vs,known,tuple(dom),goal
    return (*result,x) if domain_map else result
def vec(v,r):
    o,a,b=r;p=add(canonical(b,v),canonical(a,v),-1)
    if any(sum(e)>1 for e in p):raise ValueError('nonaffine')
    return tuple(p[tuple(int(x==i) for x in range(len(v)))] for i in range(len(v)))+(p[(0,)*len(v)],),o=='<'
def opposite(q):
    a,s=q;return tuple(-v for v in a),not s
def negrow(q):
    a,s=q;return tuple(-v for v in a),s
def combine(tab,n):
    return tuple(sum(w*tab[j][0][i] for j,w in n.items()) for i in range(len(tab[0][0]))),any(w>0 and tab[j][1] for j,w in n.items())
def normalize(row,w):
    a,s=row;d=reduce(gcd,(abs(x) for x in a),0)
    if d<=1:return row,w
    return (tuple(x//d for x in a),s),{j:k/F(d) for j,k in w.items()}
def cert(orig,*,cap=256,pairs_cap=5000):
    # Each row is an exact nonnegative linear combination of original constraints.
    store={};pairs=0
    def put(a,w,work):
        if any(abs(x).bit_length()>140 for x in a[0]):raise OverflowError
        (x,s),z=normalize(a,w)
        if not any(x[:-1]):
            if x[-1]<0 or x[-1]==0 and s:
                if any(v<0 for v in z.values()):raise AssertionError('negative proof coefficient')
                check=combine(orig,z)
                assert check==(x,s)
                return dict(weights=z,strict=s)
            return
        if x not in work or s and not work[x][0]:work[x]=(s,z)
        if len(work)>cap:raise OverflowError
    try:
        for i,k in enumerate(orig):
            t=put(k,{i:F(1)},store)
            if t:return 'certified',t,pairs
        todo=set(range(len(orig[0][0])-1))
        while todo and store:
            j=min(todo,key=lambda j:(sum(x[j]<0 for x in store)*sum(x[j]>0 for x in store),j))
            todo.remove(j);p=[];n=[];z={}
            for x,(s,w) in store.items():
                if x[j]>0:p.append((x,s,w))
                elif x[j]<0:n.append((x,s,w))
                else:z[x]=(s,w)
            for (a,s,u),(b,t,v) in product(p,n):
                pairs+=1
                if pairs>pairs_cap:raise OverflowError
                aa,bb=-b[j],a[j];r=tuple(aa*x+bb*y for x,y in zip(a,b));w={i:coef*aa for i,coef in u.items()}
                for i,coef in v.items():w[i]=w.get(i,0)+coef*bb
                got=put((r,s or t),w,z)
                if got:return 'certified',got,pairs
            store=z
    except OverflowError:return 'cap',None,pairs
    return 'feasible real relaxation',None,pairs
def encode(q):
    v,a,dom,g=q
    rows=[]
    for o,x,y in (*a,*dom):
        c=vec(v,(o,x,y));rows.append(c)
        if o=='=':rows.append(negrow(c))
    return rows,vec(v,g)
def audit(p):
    c=Counter();runs=defaultdict(Counter);templates=defaultdict(set);ledger={}
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        es=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=task(g,es)
        if not q:return
        c['parsed with explicit affine-shaped predicates']+=1
        try:u,target=encode(q)
        except ValueError:c['nonaffine or arithmetic bound']+=1;return
        c['affine encoded']+=1
        # Don't report vacuous proof from inconsistent antecedents.
        feasible,_,_=cert(u)
        if feasible!='feasible real relaxation':
            c['antecedent '+feasible]+=1;return
        result,w,num=cert([*u,opposite(target)])
        c['candidate '+result]+=1
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:c['author replay '+str(e)]+=1;return
        sp='fit' if int(H(n)[:6],16)%2==0 else 'held';d=runs[sp]
        d['roots']+=1;d[result]+=1;d['pairs explored']+=num
        if result!='certified':return
        d['strict goal']+=target[1];d['weights support total']+=len(w['weights'])
        d['uses >1 antecedent']+=sum(i<len(u) for i in w['weights'])>1
        if len(u)>1:
            indices=[];j=0
            for h in q[1]:
                if h[0]!='=':indices.append(j)
                j+=2 if h[0]=='=' else 1
            tests=[cert([*u[:i],*u[i+1:],opposite(target)])[0] for i in indices]
            if tests:d['some-row drop loses certificate']+=any(v=='feasible real relaxation' for v in tests)
        rev=cert([*u,negrow(target)])[0]
        d['same-strictness reversal infeasible']+=rev=='certified'
        o,a,b=q[-1]
        if counts(a)+counts(b)>=2 or len(u)>2:templates[sp].add((sig(a,b),o,len(q[0]),len(q[1])))
    z=read(p,inspector=go)
    return dict(scope='bounded exact rational combination proof for real-affine implication, source proof separately verified; no integer infeasibility inference',
      counts=dict(c),splits={k:dict(a) for k,a in runs.items()},distinct_nontrivial={k:len(v) for k,v in templates.items()},
      held_new_templates=len(templates['held']-templates['fit']),source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    p=tuple(r'|- ( ( ( A e. RR /\ B e. RR ) /\ A < B ) -> ( A + 1 ) < ( B + 1 ) )'.split())
    q=task(p,());u,t=encode(q)
    assert cert(u)[0]=='feasible real relaxation' and cert([*u,opposite(t)])[0]=='certified'
    assert cert([((1,0),False),((-1,0),False)])[0]=='feasible real relaxation'
    assert cert([((1,0),True),((-1,0),False)])[0]=='certified'
    assert cert([((1,-1),False),((-1,0),False)])[0]=='certified'
    assert cert([((1,0,-1),False),((1,1,0),False),((-1,1,3),False),((-1,0,0),False)])[0]=='certified'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
