"""Build and verify rational countermodels; no absence-of-proof labels."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_affine_cone_v316 import task,encode,cert,opposite
from audit_metamath_polynomial_v313 import sig
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
def valid(rows,x):
    for a,strict in rows:
        z=sum(k*v for k,v in zip(a[:-1],x))+a[-1]
        if z<0 or z==0 and strict:return False
    return True
def map_domain(q,x):
    v,_,_,_,d=q
    for n,y in zip(v,x):
        c=d[n]
        if c&{'ZZ','NN','NN0'} and y.denominator!=1:return False
        if 'NN' in c and y<=0 or 'NN0' in c and y<0:return False
    return True
def witness(raw):
    m=len(raw[0][0])-1
    now={};record=[]
    def put(z,row,strict):
        if max(abs(a).bit_length() for a in row)>130:raise OverflowError
        if not any(row[:-1]):
            if row[-1]<0 or row[-1]==0 and strict:raise ArithmeticError
            return
        z[row]=z.get(row,False) or strict
        if len(z)>240:raise OverflowError
    try:
        for a,b in raw:put(now,a,b)
        remain=set(range(m));pairing=0
        while remain:
            i=min(remain,key=lambda i:(sum(a[i]>0 for a in now)*sum(a[i]<0 for a in now),i))
            remain.remove(i);record.append((i,now))
            low=[];high=[];carry={}
            for v,s in now.items():
                if v[i]>0:low.append((v,s))
                elif v[i]<0:high.append((v,s))
                else:carry[v]=s
            for (a,s),(b,t) in product(low,high):
                pairing+=1
                if pairing>3500:raise OverflowError
                put(carry,tuple(a[i]*w-b[i]*z for z,w in zip(a,b)),s or t)
            now=carry
    except OverflowError:return 'cap',None
    except ArithmeticError:return 'infeasible',None
    x=[Q(0)]*m
    for i,z in reversed(record):
        lo=hi=None;ls=hs=False
        for a,s in z.items():
            if not a[i]:continue
            v=-(Q(a[-1])+sum((x[j]*a[j] for j in range(m) if i!=j),Q(0)))/a[i]
            if a[i]>0:
                if lo is None or v>lo:lo,ls=v,s
                elif v==lo:ls|=s
            elif hi is None or v<hi:hi,hs=v,s
            elif v==hi:hs|=s
        if lo is not None and hi is not None:
            if lo>hi or lo==hi and (ls or hs):raise AssertionError('inconsistent reconstructed endpoint')
            x[i]=(lo+hi)/2
        elif lo is not None:x[i]=lo+1
        elif hi is not None:x[i]=hi-1
    assert valid(raw,x)
    return 'witness',tuple(x)
def audit(p):
    c=Counter();sc=defaultdict(Counter);templates=defaultdict(set)
    def go(n,k,proof,g,m,active,hmap,ass,vs,dv):
        es=[hmap[x][1] for x in m if hmap[x][0]=='$e']
        q=task(g,es,domain_map=True)
        if not q:return
        try:rows,target=encode(q[:4])
        except ValueError:return
        if cert(rows)[0]!='feasible real relaxation' or cert([*rows,opposite(target)])[0]!='certified':return
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv)
        except ProofError as e:c['author replay '+str(e)]+=1;return
        group='fit' if int(H(n)[:6],16)%2==0 else 'held';r=sc[group]
        r['authored roots']+=1;offset=0
        for j,(o,a,b) in enumerate(q[1]):
            length=2 if o=='=' else 1;start=offset;offset+=length
            kept=rows[:start]+rows[offset:];neg=opposite(target)
            r['single hypothesis removed']+=1
            if cert([*kept,neg])[0]=='certified':
                r['still entailed by remainder']+=1
                continue
            status,x=witness([*kept,neg])
            if status!='witness':r[status]+=1;continue
            if not map_domain(q,x):r['outside declared number domain']+=1;continue
            assert not valid(rows[start:offset],x)
            assert not valid([target],x)
            r['verified exact countermodel']+=1
            y,a,b=q[3]
            templates[group].add((sig(a,b),y,len(q[0]),len(q[1]),o,j))
    z=read(p,inspector=go)
    return dict(scope='rational assignment verified against the surviving author premises and declared domains; intervention not additional authored theorem',
       source_filters=dict(c),splits={k:dict(v) for k,v in sc.items()},distinct={k:len(v) for k,v in templates.items()},
       held_distinct_excluding_fit=len(templates['held']-templates['fit']),source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    a=[((1,0),True),((-1,1),True)]
    s,x=witness(a);assert s=='witness' and x==(Q(1,2),) and type(x[0]) is Q
    a=[((3,-1),False),((-3,1),False)]
    s,x=witness(a);assert s=='witness' and x==(Q(1,3),) and type(x[0]) is Q
    a=[((1,0),True),((-1,0),False)]
    assert witness(a)==('infeasible',None)
    a=[((1,1,0),True),((-1,1,0),False)]
    s,x=witness(a);assert s=='witness' and valid(a,x)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
