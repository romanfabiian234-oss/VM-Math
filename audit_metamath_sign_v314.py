"""Sound restricted term-sign certificates plus exact replay of authored inequalities."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_numeric_v312 import atom
from audit_metamath_polynomial_v313 import unparen,split,canonical,add,counts,sig
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
DOM={'RR','QQ','ZZ','NN','NN0'}
REL=('<','<_')
def var(x):return len(x)==1 and x.isalpha() and x.isascii()

def problem(g,essential=(),*,allow_order=False):
    if not g or g[0]!='|-' or len(g)>170:return
    prem=[]
    for e in essential:
        if not e or e[0]!='|-':return
        prem.append(e[1:])
    root=unparen(g[1:])
    while (q:=split(root,'->')) is not None:
        prem.append(q[0]);root=unparen(q[1])
        if len(prem)>15:return
    def unpack(a):
        a=unparen(a)
        z=split(a,'/\\')
        if z:return [*unpack(z[0]),*unpack(z[1])]
        if len(a)!=3:return [None]
        return [tuple(a)]
    facts=[y for a in prem for y in unpack(a)]
    if None in facts:return
    domains={};signs=defaultdict(set);pairs=set()
    for u,o,w in facts:
        if o=='e.' and var(u) and w in DOM:
            domains.setdefault(u,set()).add(w)
            if w in ('NN','NN0'):signs[u].add('nonnegative')
        elif o in REL and ((u=='0' and var(w)) or (w=='0' and var(u))):
            if u=='0':signs[w].add('positive' if o=='<' else 'nonnegative')
            else:signs[u].add('negative' if o=='<' else 'nonpositive')
        elif allow_order and o in REL and var(u) and var(w) and u!=w:
            pairs.add((u,w,o=='<'))
        else:return
    if not set(signs)<=set(domains) or any(x not in domains or y not in domains for x,y,_ in pairs):return
    if len(domains)>5:return
    for eq in REL:
        z=split(root,eq)
        if z is not None:
            try:x,i=atom(z[0],variables=domains);y,j=atom(z[1],variables=domains)
            except ValueError:return
            if (i,j)!=(len(z[0]),len(z[1])):return
            return tuple(sorted(domains)),dict(signs),tuple(sorted(pairs)),x,y,eq=='<'
def signcodes(v,signs):
    order=[]
    for x in v:
        a=signs.get(x,())
        plus=bool(set(a)&{'positive','nonnegative'})
        minus=bool(set(a)&{'negative','nonpositive'})
        if plus and minus:
            if 'positive' in a or 'negative' in a:raise ValueError('inconsistent sign constraints')
            order.append('zero')
        elif plus:order.append('positive' if 'positive' in a else 'nonnegative')
        elif minus:order.append('negative' if 'negative' in a else 'nonpositive')
        else:order.append('unknown')
    return tuple(order)
def normalize(p,codes):
    new=Counter();support=[]
    for exp,coef in p.items():
        if any(a and c=='zero' for a,c in zip(exp,codes)):continue
        if sum(a for a,c in zip(exp,codes) if c in ('negative','nonpositive'))%2:coef=-coef
        new[exp]+=coef
    return Counter({k:v for k,v in new.items() if v})
def cone(p,codes):
    if not p:return 'zero'
    strict=False
    for ex,c in p.items():
        if c<0 or any(e%2 and s=='unknown' for e,s in zip(ex,codes)):return 'unknown'
        strict|=all(not e or s in ('positive','negative') for e,s in zip(ex,codes))
    return 'positive' if strict else 'nonnegative'
def certify(q,reverse=False):
    v,s,_,a,b,strict=q
    codes=signcodes(v,s)
    d=add(canonical(b,v),canonical(a,v),-1)
    if reverse:d=Counter({k:-x for k,x in d.items()})
    d=normalize(d,codes)
    pos=cone(d,codes)
    if pos=='positive' or not strict and pos in ('zero','nonnegative'):return 'certified'
    neg=cone(Counter({k:-x for k,x in d.items()}),codes)
    if neg=='positive' or strict and neg in ('zero','nonnegative'):return 'refuted'
    return 'unknown'

def audit(p):
    c=Counter();spl=defaultdict(Counter);keys=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        es=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=problem(g,es)
        if q is None:return
        c['parsed inequality']+=1
        v,sg,_,a,b,strict=q
        try:res=certify(q);rev=certify(q,True)
        except ValueError:c['normalization or domain refused']+=1;return
        c['normalized '+res]+=1
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:c['author replay '+str(e)]+=1;return
        c['authored replay verified']+=1
        root='fit' if int(H(n)[:6],16)%2==0 else 'held';s=spl[root]
        s['roots']+=1;s[res]+=1;s['strict authored']+=strict
        if res=='certified':
            s['reverse refuted']+=rev=='refuted'
            if counts(a)+counts(b)>=2:keys[root].add((sig(a,b),strict,signcodes(v,sg)))
    z=read(p,inspector=go)
    return dict(scope='exact coefficient sign certificate over explicit real domains, with verified authored proof',
       counts=dict(c),splits={k:dict(q) for k,q in spl.items()},distinct_nontrivial={k:len(v) for k,v in keys.items()},
       held_distinct_excluding_fit=len(keys['held']-keys['fit']),source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    q=problem(tuple(r'|- ( ( A e. RR /\ 0 <_ A ) -> ( A + 1 ) < ( ( 2 x. A ) + 2 ) )'.split()))
    assert certify(q)=='certified' and certify(q,True)=='refuted'
    q=problem(tuple('|- ( A e. RR -> 0 <_ ( A x. A ) )'.split()))
    assert certify(q)=='certified' and certify(q,True)=='unknown'
    q=problem(tuple('|- ( A e. RR -> 0 < ( A x. A ) )'.split()))
    assert certify(q)=='unknown'
    q=problem(tuple(r'|- ( ( A e. RR /\ A < 0 ) -> A < 0 )'.split()))
    assert certify(q)=='certified'
    assert not problem(tuple('|- ( A e. CC -> A < A )'.split()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
