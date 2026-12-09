"""Exact numerical evaluation of bounded, authored Metamath expression equality."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
BINARY={'+','-','x.','/','^','mod'}
TOK=BINARY|{'-u',';','(',')',*'0123456789'}
def atom(t,j=0,d=0,*,variables=frozenset()):
    if d>30 or j>=len(t):raise ValueError('syntax')
    x=t[j];j+=1
    if x in variables:return x,j
    if x in '0123456789' and len(x)==1:return int(x),j
    if x==';':
        a,j=atom(t,j,d+1,variables=variables)
        if not isinstance(a,int) or a<0 or j>=len(t) or not (len(t[j])==1 and t[j].isdecimal()):raise ValueError('decimal')
        return 10*a+int(t[j]),j+1
    if x=='-u':
        a,j=atom(t,j,d+1,variables=variables);return ('neg',a),j
    if x!='(':raise ValueError('atom')
    a,j=atom(t,j,d+1,variables=variables)
    if j>=len(t) or t[j] not in BINARY:raise ValueError('operator')
    o=t[j];b,j=atom(t,j+1,d+1,variables=variables)
    if j>=len(t) or t[j]!=')':raise ValueError('closing paren')
    return (o,a,b),j+1
def formula(s):
    if not s or s[0]!='|-' or s.count('=')!=1:return
    e=s.index('=')
    lhs,rhs=s[1:e],s[e+1:]
    if not lhs or not rhs or len(lhs)+len(rhs)>160 or not (set(lhs)|set(rhs))<=TOK:return
    a,i=atom(lhs);b,j=atom(rhs)
    if (i,j)!=(len(lhs),len(rhs)):raise ValueError('full consumption')
    return a,b
def op(o,a,b=None):
    a=F(a);b=None if b is None else F(b)
    if o=='neg':r=-a
    elif o=='+':r=a+b
    elif o=='-':r=a-b
    elif o=='x.':r=a*b
    elif o=='/':r=a/b
    elif o=='^':
        if b.denominator!=1 or not 0<=b<=600 or a==0 and b==0 or abs(a.numerator).bit_length()*max(1,int(b))>9000:
            raise ValueError('power bound')
        r=a**int(b)
    elif o=='mod':
        if a.denominator!=1 or b.denominator!=1 or b<=0:raise ValueError('noninteger modulus')
        r=a%b
    else:raise ValueError('operator')
    if max(abs(r.numerator).bit_length(),r.denominator.bit_length())>10000:raise ValueError('number bound')
    return r
def exact(t):
    if isinstance(t,int):return F(t)
    return op(t[0],*(exact(x) for x in t[1:]))
def shape(t):
    if isinstance(t,int):return 'n'
    return (t[0],*(shape(x) for x in t[1:]))
def kinds(t):
    if isinstance(t,int):return Counter()
    return sum((kinds(a) for a in t[1:]),Counter({t[0]:1}))
def flatten(t):
    if isinstance(t,int):return [t]
    o,*q=t
    if o=='neg':
        if not isinstance(q[0],int):raise ValueError('unary grouping control unsupported')
        return [-q[0]]
    return [*flatten(q[0]),o,*flatten(q[1])]
def flat(t):
    s=flatten(t);r=F(s[0])
    for i in range(1,len(s),2):r=op(s[i],r,s[i+1])
    return r
def audit(p):
    q=Counter();tally=defaultdict(Counter);data=[]
    def inspect(n,kind,proof,g,m,active,hmap,ass,vs,dv):
        try:x=formula(g)
        except ValueError as e:q['syntax refused']+=1;return
        if not x:return
        lhs,rhs=x;ops=kinds(lhs)
        if not ops and kinds(rhs):lhs,rhs=rhs,lhs;ops=kinds(lhs)
        if not ops:return
        q['numeric operator equality']+=1
        try:
            y=exact(lhs)
            gold=exact(rhs)
        except (ValueError,ArithmeticError):q['numeric bound or domain refusal']+=1;return
        if y!=gold:q['exact arithmetic disagree']+=1;return
        q['exact arithmetic agree']+=1
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:q['author replay '+str(e)]+=1;return
        q['authored and numeric verified']+=1
        c=tally['nested' if sum(ops.values())>=2 else 'single'];c['roots']+=1
        c['has numeric RHS literal']+=int(isinstance(rhs,int))
        c['three or more operations']+=int(sum(ops.values())>=3)
        c['uses division power modulus']+=bool(set(ops)&{'/','^','mod'})
        try:naive=flat(lhs)
        except (ValueError,ArithmeticError):c['left reduction unsupported']+=1
        else:c['left reduction changes exact outcome']+=naive!=y
        data.append((n,H(shape(lhs)),len(ops),sum(ops.values())))
    b=read(p,inspector=inspect)
    parts=defaultdict(set);u=defaultdict(set)
    for n,s,q1,q2 in data:
        if q2<2:continue
        t='fit' if int(H(n)[:6],16)%2==0 else 'held'
        parts[t].add(s);u[t].add(n)
    return dict(scope='verified author root plus independent closed exact expression evaluation; no language or model results',
      counts=dict(q),classes={k:dict(c) for k,c in tally.items()},nested_original_roots={k:len(v) for k,v in u.items()},
      nested_unique_templates={k:len(v) for k,v in parts.items()},
      held_nested_templates_excluding_fit=len(parts['held']-parts['fit']),
      source_sha256=b['source_sha256'],fit_admitted=False)
def check():
    a,b=formula(tuple('|- ( ( 2 + ; 1 0 ) x. 3 ) = ; 3 6'.split()))
    assert exact(a)==exact(b)==36 and sum(kinds(a).values())==2
    a,b=formula(tuple('|- ( 2 + ( 3 x. 4 ) ) = ; 1 4'.split()))
    assert exact(a)==14 and flat(a)==20
    assert exact(('mod',('neg',1),41))==40
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
