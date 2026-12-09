"""Order gap substitution for polynomial sign certificates."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_polynomial_v313 import add,mul,canonical,sig,counts
from audit_metamath_sign_v314 import problem,certify,signcodes,normalize,cone
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic

def gaps(v,signs,edges):
    par={}
    for a,b,s in edges:
        if b in par and par[b][0]!=a:raise ValueError('multiple distinct parents')
        par[b]=(a,s or par.get(b,(a,False))[1])
    names=tuple(sorted(set(v)-set(par)))+tuple('$'+x for x in sorted(par))
    for x in v:
        y=x;seen=set()
        while y in par:
            if y in seen:raise ValueError('cyclic assumptions')
            seen.add(y);y=par[y][0]
    def unit(x):
        return Counter({tuple(int(y==x) for y in names):1})
    stock={}
    def term(x):
        if x in stock:return stock[x]
        if x not in par:z=unit(x)
        else:z=add(term(par[x][0]),unit('$'+x))
        stock[x]=z;return z
    code_map=dict(zip(v,signcodes(v,signs)))
    codes=tuple(('positive' if par[x[1:]][1] else 'nonnegative') if x.startswith('$') else code_map[x] for x in names)
    return [term(x) for x in v],codes
def subst_poly(p,terms,n):
    z=Counter()
    for ex,v in p.items():
        s=Counter({(0,)*n:v})
        for b,k in zip(terms,ex):
            for _ in range(k):s=mul(s,b)
        z=add(z,s)
    return z
def compare(q,reverse=False):
    v,s,edges,a,b,strict=q
    t,c=gaps(v,s,edges)
    p=add(canonical(b,v),canonical(a,v),-1)
    if reverse:p=Counter({x:-y for x,y in p.items()})
    d=normalize(subst_poly(p,t,len(c)),c)
    stat=cone(d,c)
    if stat=='positive' or (not strict and stat in ('zero','nonnegative')):return 'certified'
    neg=cone(Counter({k:-v for k,v in d.items()}),c)
    if neg=='positive' or (strict and neg in ('zero','nonnegative')):return 'refuted'
    return 'unknown'
def audit(p):
    totals=Counter();rows=defaultdict(Counter);shape=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        e=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=problem(g,e,allow_order=True)
        if not q or not q[2]:return
        totals['parsed with explicit intervariable order']+=1
        v,s,edges,a,b,t=q
        try:base=certify(q);gap=compare(q);rev=compare(q,True)
        except ValueError:totals['out of domain or graph scope']+=1;return
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:totals['author replay '+str(e)]+=1;return
        totals['authored replay verified']+=1
        g='fit' if int(H(n)[:6],16)%2==0 else 'held'
        r=rows[g];r['roots']+=1;r['simple '+base]+=1;r['gap '+gap]+=1
        r['new certificate from order gap']+=gap=='certified' and base!='certified'
        r['lost certificate']+=base=='certified' and gap!='certified'
        r['strict proof']+=bool(t);r['at least 2 order premises']+=len(edges)>=2
        if gap=='certified':
            r['reverse refuted']+=rev=='refuted'
            if counts(a)+counts(b)>=2:shape[g].add((sig(a,b),t,len(v),len(edges)))
    out=read(p,inspector=go)
    return dict(scope='single-parent acyclic gap substitution over explicit real-domain polynomial inequalities',
       totals=dict(totals),splits={k:dict(v) for k,v in rows.items()},distinct_nontrivial={k:len(v) for k,v in shape.items()},
       held_new_templates=len(shape['held']-shape['fit']),source_sha256=out['source_sha256'],fit_admitted=False)
def check():
    q=problem(tuple(r'|- ( ( ( A e. RR /\ B e. RR ) /\ A < B ) -> ( A + 1 ) < ( B + 1 ) )'.split()),allow_order=True)
    assert certify(q)=='unknown' and compare(q)=='certified' and compare(q,True)=='refuted'
    q=problem(tuple(r'|- ( ( ( A e. RR /\ B e. RR ) /\ A <_ B ) -> ( A + 1 ) < ( B + 1 ) )'.split()),allow_order=True)
    assert compare(q)=='unknown'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
