"""Bounded goal-targeted search, with exact verification of both applications."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,subst,ProofError,pair
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_registry_v297 import Registry,state_windows,visible
from experiment_queue import atomic

def edge(name,ass,hmap,parts,d,vs,dv):
    t,hs,_=ass[name];known={};seq=[];i=0
    for k in hs:
        kind,r=hmap[k]
        arg=(r[0],*d[r[1]]) if kind=='$f' else parts[i]
        i+=int(kind=='$e')
        j='@'+str(len(seq));seq.append(j);known[j]=('$e',arg)
    out=subst(t,d)
    verify((*seq,name),out,(),set(seq),{**known,**{n:hmap[n] for n in hs}},{name:ass[name]},vs,dv)
    return out
def obligations(g,facts,typed,options,hmap,ass,vs,dv,*,miss_limit=1,arity=3,order_support=False,free_terms=0,telemetry=None):
    index=defaultdict(list)
    for typ,t in sorted(typed):
        if t:index[typ,t[0]].append(t)
    fs=sorted(facts); fk={f:set(f) for f in fs};out={}; direct=0; truncated=0
    focus=set(g)|set().union(*(set(f) for f in facts))
    bytype=defaultdict(list)
    if free_terms:
        for t,v in sorted(typed,key=lambda a:(-len(set(a[1])&focus),len(a[1]),a[1])):bytype[t].append(v)
    for name in options:
        target,hs,ds=ass[name]; calls=0
        vt={hmap[x][1][1]:hmap[x][1][0] for x in hs if hmap[x][0]=='$f'}
        ps=tuple(hmap[x][1] for x in hs if hmap[x][0]=='$e')
        if not 1<=len(ps)<=arity or len(target)>92:continue
        def walk(a,b,d,i=0,j=0):
            nonlocal calls
            calls+=1
            if calls>700:raise TimeoutError
            if i==len(a):
                if j==len(b):yield d
                return
            if j==len(b):return
            x=a[i]
            if x not in vt:
                if x==b[j]:yield from walk(a,b,d,i+1,j+1)
            elif x in d:
                v=d[x]
                if b[j:j+len(v)]==v:yield from walk(a,b,d,i+1,j+len(v))
            else:
                for v in index.get((vt[x],b[j]),()):
                    if b[j:j+len(v)]==v:yield from walk(a,b,{**d,x:v},i+1,j+len(v))
        if order_support:
            possible=[tuple(f for f in fs if len(f)>=len(p) and set(p).difference(vt)<=fk[f]) for p in ps]
            order=sorted(range(len(ps)),key=lambda j:(len(possible[j]),-len(ps[j]),j))
        else:
            possible=[fs for q in ps];order=list(range(len(ps)))
        def others(d,skip,k=0):
            if k==len(ps):
                if set(d)==set(vt):yield d
                elif free_terms and skip:
                    absent=tuple(set(vt)-set(d))
                    if len(absent)==1:
                        q=absent[0]
                        for v in bytype[vt[q]][:free_terms]:
                            if telemetry is not None:telemetry['tried past free binding']+=1
                            yield {**d,q:v}
                return
            j=order[k]
            if j in skip:yield from others(d,skip,k+1);return
            for f in possible[j]:
                for e in walk(ps[j],f,d):yield from others(e,skip,k+1)
        try:
            for d in walk(target,g,{}):
                for s in (frozenset(q) for k in range(miss_limit+1) for q in combinations(range(len(ps)),k)):
                    for e in others(d,s):
                        p=tuple(subst(t,e) for t in ps)
                        if any(len(t)>92 for t in p):continue
                        missing=tuple(sorted(set(q for q in p if q not in facts)))
                        if len(missing)>miss_limit or any(j not in s and q not in facts for j,q in enumerate(p)):continue
                        if g in missing:continue
                        try:assert edge(name,ass,hmap,p,e,vs,dv)==g
                        except ProofError:continue
                        if not missing: direct+=1
                        else:
                            out.setdefault(missing[0] if miss_limit==1 else missing,(name,p,e))
                            if len(out)>=24:return out,direct,truncated
        except TimeoutError:truncated+=1
    return out,direct,truncated

def pooltypes(tr,active,hmap,j):
    typed={(a[0],a[1:]) for _,a,_ in tr[:j] if a[0] in ('wff','class','setvar') and len(a)<=92}
    typed.update((hmap[h][1][0],hmap[h][1][1:]) for h in active if hmap[h][0]=='$f')
    return frozenset(typed)
def solve(label,g,facts,typed,reg,hmap,ass,vs,dv):
    names=reg.top(g,facts,vs);const=set(g)-vs
    admissible=tuple(n for n in names if all(x in const or x in vs for x in ass[n][0]))
    found,one,truncated=obligations(g,facts,typed,admissible,hmap,ass,vs,dv)
    if one:return dict(direct=1,goal_conclusion_budget=truncated)
    base=dict(direct=0,obligations=len(found),goal_conclusion_budget=truncated)
    if not found:return base
    def similarity(a,b):
        x,y=set(a),set(b);return len(x&y)/max(1,len(x|y))
    order1=sorted(found,key=lambda f:(len(f),f))[:8]
    order2=sorted(found,key=lambda f:(-similarity(f,g),len(f),f))[:8]
    validated={};caps=0
    for p in list(dict.fromkeys(order1+order2))[:12]:
        rules=reg.top(p,facts,vs)
        a,cap=action_sets(facts,typed,rules,hmap,ass,vs,dv,p)
        caps+=int(cap)
        if p not in a:continue
        n,pp,z=found[p]
        assert all(x in facts|{p} for x in pp)
        assert edge(n,ass,hmap,pp,z,vs,dv)==g
        validated[p]=a[p][0]
    base['forward budgets']=caps
    base['shortest-first solved']=int(any(p in validated for p in order1))
    base['goal-overlap solved']=int(any(p in validated for p in order2))
    base['verified two-action solution']=bool(validated)
    base['verified multiple intermediate options']=len(validated)>1
    return base
def audit(p):
    reg=Registry();ct=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def inspect(label,kind,proof,goal,m,active,hmap,ass,vs,dv):
        residue=int(H(label)[:6],16)%64
        if residue not in (7,8) or int(sha256(label.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=ct[kind]
        if c['checked roots']>=155:return
        c['checked roots']+=1
        tr=[]
        try:verify(proof,goal,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:c['source '+str(e)]+=1;return
        for _,k,j,_,_,needed in state_windows(label,tr,active,hmap):
            g=tr[k][1];facts=visible(label,tr,active,hmap,k,j,needed)
            if facts is None:continue
            key=H(tuple('@' if x in vs else x for x in g))
            if key in seen[kind,residue]:continue
            seen[kind,residue].add(key)
            typed=pooltypes(tr,active,hmap,j)
            if len(typed)>260:c['typing pool cap']+=1;break
            reg.extend(ass,hmap)
            out=solve(label,g,facts,typed,reg,hmap,ass,vs,dv)
            rows.append((kind,residue,key,out));break
    z=read(p,inspector=inspect)
    fit={(k,h) for k,r,h,_ in rows if r==7};stats=defaultdict(Counter)
    for k,r,h,row in rows:
        t=k+('/fit' if r==7 else '/hold');c=stats[t]
        if r==8 and (k,h) in fit:c['cross family duplicates removed']+=1;continue
        c['roots']+=1;c['has inferred obligation']+=bool(row.get('obligations'))
        for q,v in row.items():c[q]+=int(v)
    return dict(scope='two-action exact target verification, chronology and past inputs only, without conditioning on gold labels',
         coverage={k:dict(v) for k,v in ct.items()},results={k:dict(v) for k,v in stats.items()},
         source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    h={'wp':('$f',('wff','p')),'wq':('$f',('wff','q')),'wr':('$f',('wff','r')),
       'h1':('$e',('|-','p','->','q')),'h2':('$e',('|-','q','->','r'))}
    a={'syl':(('|-','p','->','r'),('wp','wq','wr','h1','h2'),())}
    t={('wff',(q,)) for q in 'ABC'}
    g=('|-','A','->','C');start=('|-','A','->','B')
    o,n,c=obligations(g,{start},t,('syl',),h,a,set('ABC'),set())
    assert ('|-','B','->','C') in o and not n and not c
    o,n,c=obligations(g,{start,('|-','B','->','C')},t,('syl',),h,a,set('ABC'),set())
    assert n
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
