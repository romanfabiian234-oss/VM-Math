"""Exact polynomial identity replay with explicit field-membership premises."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_numeric_v312 import atom
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
MEM=frozenset(('CC','RR','QQ','ZZ','NN','NN0'))
def unparen(s):
    if not s or s[0]!='(' or s[-1]!=')':return s
    d=0
    for i,x in enumerate(s):
        if x=='(':d+=1
        if x==')':d-=1
        if d<0:raise ValueError('unbalanced')
        if not d and i<len(s)-1:return s
    if d:raise ValueError('unbalanced')
    return s[1:-1]
def split(s,op):
    h=0;starts=[]
    for i,x in enumerate(s):
        if x=='(':h+=1
        elif x==')':h-=1
        elif not h and x==op:starts.append(i)
    if h or len(starts)!=1:return
    i=starts[0];return s[:i],s[i+1:]
def memberships(s):
    q=unparen(s); x=split(q,'/\\')
    if x:
        a,b=map(memberships,x);return a|b
    if len(q)!=3 or q[1]!='e.' or q[2] not in MEM:raise ValueError('domain')
    v=q[0]
    if len(v)!=1 or not (v.isupper() or v.islower()):raise ValueError('domain variable')
    return {v}
def equation(g):
    if not g or g[0]!='|-' or len(g)>155:return
    q=split(unparen(g[1:]),'->')
    if not q:return
    f=split(unparen(q[1]),'=')
    if not f:return
    try:v=memberships(q[0])
    except ValueError:return
    if not 1<=len(v)<=5:return
    try:
        a,i=atom(f[0],variables=v)
        b,j=atom(f[1],variables=v)
    except ValueError:return
    if i!=len(f[0]) or j!=len(f[1]):return
    return tuple(sorted(v)),a,b
def add(a,b,k=1):
    q=Counter(a)
    for x,z in b.items():
        q[x]+=k*z
        if not q[x]:del q[x]
    return q
def mul(a,b):
    q=Counter()
    for x,r in a.items():
        for y,s in b.items():
            k=tuple(a+b for a,b in zip(x,y));q[k]+=r*s
            if not q[k]:del q[k]
            if sum(k)>12 or len(q)>900:raise ValueError('polynomial cap')
    return q
def canonical(t,v):
    z=(0,)*len(v)
    if isinstance(t,int):return Counter({z:t}) if t else Counter()
    if isinstance(t,str):return Counter({tuple(int(x==t) for x in v):1})
    o,*a=t
    if o=='neg':return add({},canonical(a[0],v),-1)
    q=canonical(a[0],v)
    if o=='^':
        n=a[1]
        if not isinstance(n,int) or not 0<=n<=6:raise ValueError('power domain')
        r=Counter({z:1})
        for i in range(n):r=mul(r,q)
        return r
    if o not in ('+','-','x.'):raise ValueError('non-polynomial')
    r=canonical(a[1],v)
    return mul(q,r) if o=='x.' else add(q,r,1 if o=='+' else -1)
def counts(t):
    if not isinstance(t,tuple):return 0
    return 1+sum(counts(x) for x in t[1:])
def sig(a,b):
    labels={}
    def s(t):
        if isinstance(t,int):return 'num'
        if isinstance(t,str):
            if t not in labels:labels[t]='v'+str(len(labels))
            return labels[t]
        return (t[0],*(s(x) for x in t[1:]))
    return H((s(a),s(b)))
def swaps(t):
    if not isinstance(t,tuple):return
    if t[0]=='-' and t[1]!=t[2]:yield ('-',t[2],t[1])
    for i,x in enumerate(t[1:],1):
        for y in swaps(x):yield (*t[:i],y,*t[i+1:])
def audit(p):
    c=Counter();scope=defaultdict(Counter);sets=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        q=equation(g)
        if q is None:return
        v,a,b=q
        if not counts(a)+counts(b):return
        c['parsed']+=1
        try:pa,pb=canonical(a,v),canonical(b,v)
        except ValueError:c['nonpolynomial or bound']+=1;return
        if pa!=pb:c['math meaning disagreed']+=1;return
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:c['author replay '+str(e)]+=1;return
        c['author and identity verified']+=1
        grp='fit' if int(H(n)[:6],16)%2==0 else 'hold'
        s=scope[grp];s['all roots']+=1
        s['two or more variables']+=int(len(v)>=2)
        s['three or more arithmetic operations']+=int(counts(a)+counts(b)>=3)
        s['different AST same polynomial']+=int(a!=b)
        if counts(a)+counts(b)>=3 and a!=b:sets[grp].add(sig(a,b))
        for p in swaps(a):
            try:changed=canonical(p,v)
            except ValueError:continue
            s['operand reversals checked']+=1;s['reversal breaks identity']+=int(changed!=pb)
    z=read(p,inspector=go)
    return dict(scope='closed formal field identities; exact coefficient normalization and replay of authored proof; not natural language',
      totals=dict(c),splits={k:dict(v) for k,v in scope.items()},distinct_nested_shapes={k:len(v) for k,v in sets.items()},
      held_new_nested_shapes=len(sets['hold']-sets['fit']),source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    p=tuple(r'|- ( ( A e. CC /\ B e. RR ) -> ( ( A + B ) x. ( A - B ) ) = ( ( A ^ 2 ) - ( B ^ 2 ) ) )'.split())
    v,a,b=equation(p)
    assert canonical(a,v)==canonical(b,v)
    assert canonical(next(swaps(a)),v)!=canonical(b,v)
    assert equation(tuple(s if s!='CC' else 'V' for s in p)) is None
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
