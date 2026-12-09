"""Exact rational inequalities with proved nonzero denominator signs."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_polynomial_v313 import canonical,add,mul,sig
from audit_metamath_sign_v314 import problem,signcodes,normalize,cone
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
def neg(p):return Counter({k:-v for k,v in p.items()})
def sign(p,c):
    if cone(normalize(p,c),c)=='positive':return 1
    if cone(normalize(neg(p),c),c)=='positive':return -1
    return 0
def fraction(t,v,c):
    one=Counter({(0,)*len(v):1})
    if not isinstance(t,tuple):return canonical(t,v),one,Counter()
    a,*x=t
    p,q,k=fraction(x[0],v,c)
    if a=='neg':return neg(p),q,k
    if a=='^':
        n=x[1]
        if not isinstance(n,int) or not 0<=n<=4 or not p and n==0:raise ValueError('power scope')
        u,z=one,one
        for _ in range(n):u=mul(u,p);z=mul(z,q)
        return u,z,k
    b,d,j=fraction(x[1],v,c);k.update(j)
    if a=='/':
        polarity=sign(b,c)
        if not polarity:raise ValueError('denominator sign unknown')
        k['positive divisor numerator' if polarity==1 else 'negative divisor numerator']+=1
        return mul(p,d),mul(q,b),k
    if a in ('+','-'):return add(mul(p,d),mul(b,q),1 if a=='+' else -1),mul(q,d),k
    if a=='x.':return mul(p,b),mul(q,d),k
    raise ValueError('nonrational operator')
def hasdivision(t):return isinstance(t,tuple) and (t[0]=='/' or any(hasdivision(x) for x in t[1:]))
def solve(q):
    v,s,_,a,b,st=q;c=signcodes(v,s)
    p,d,k=fraction(a,v,c);r,e,l=fraction(b,v,c);k.update(l)
    den=mul(d,e);s=sign(den,c)
    if not s:return 'unknown final denominator sign',None,k
    k['reversed on cross multiplication']+=int(s<0)
    delta=add(mul(r,d),mul(p,e),-1)
    if s<0:delta=neg(delta)
    def cert(x):
        q=cone(normalize(x,c),c)
        if q=='positive' or (not st and q in ('zero','nonnegative')):return 'certified'
        if cone(normalize(neg(x),c),c)=='positive' or st and cone(normalize(neg(x),c),c) in ('zero','nonnegative'):
            return 'refuted'
        return 'unknown'
    return cert(delta),cert(neg(delta)),k
def audit(p):
    ct=Counter();seq=defaultdict(Counter);ss=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        es=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=problem(g,es)
        if not q or not any(hasdivision(t) for t in q[-3:-1]):return
        ct['typed rational inequality']+=1
        try:a,b,c=solve(q)
        except ValueError as e:ct[str(e)]+=1;return
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:ct['author replay '+str(e)]+=1;return
        grp='fit' if int(H(n)[:6],16)%2==0 else 'held';s=seq[grp];s['roots']+=1;s[a]+=1;s.update(c)
        if a=='certified':
            s['reverse refuted']+=b=='refuted'
            ss[grp].add((sig(q[-3],q[-2]),q[-1],len(q[0])))
    z=read(p,inspector=go)
    return dict(scope='sign-safe exact rational cross-multiplication under explicit domain assumptions',
       counts=dict(ct),splits={k:dict(v) for k,v in seq.items()},held_new_shapes=len(ss['held']-ss['fit']),
       source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    q=problem(tuple(r'|- ( ( A e. RR /\ A < 0 ) -> ( 1 / A ) < 0 )'.split()))
    a,b,c=solve(q)
    assert a=='certified' and b=='refuted' and c['reversed on cross multiplication']==1
    q=problem(tuple('|- ( A e. RR -> ( 1 / A ) < 0 )'.split()))
    try:solve(q)
    except ValueError as e:assert str(e)=='denominator sign unknown'
    else:raise AssertionError('must abstain')
    q=problem(tuple(r'|- ( ( A e. RR /\ 0 < A ) -> 0 < ( 1 / A ) )'.split()))
    assert solve(q)[0]=='certified'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
