"""Human observed rewrite transition reference ordering, never alternate legality claims."""
import argparse, re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from audit_leandojo_exports_v281 import EXPECTED,SHAPE,check_source,connected,hashtext,norm,select,valid
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
HELD={'Combinatorics','MeasureTheory','NumberTheory'}
SOURCE={k:v for k,v in EXPECTED.items() if v=='train'}
TACTIC=re.compile(r'\s*(rw|nth_rw|simp|simp_rw|simpa|convert)\b')
def sg(s):
    # No named subgoal/case or multiple goals; retain literal scope.
    if s.count('⊢')!=1 or '\ncase ' in s or s.startswith('case '):return
    scope,goal=s.split('⊢')
    ts=tuple(SHAPE.findall(goal))
    if not 4<=len(ts)<=72:return
    return norm(scope),ts
def content(t):
    return frozenset(t)
def distances(a,b):
    c=Counter(a);d=Counter(b)
    j=len(content(a)&content(b))/max(1,len(content(a)|content(b)))
    bag=sum((c&d).values())/max(len(a),len(b))
    pairs=lambda q:set(zip(q,q[1:]))
    p,q=pairs(a),pairs(b)
    bigram=len(p&q)/max(1,len(p|q))
    prefix=0
    for u,v in zip(a,b):
        if u!=v:break
        prefix+=1
    return bag,j,bigram,prefix/min(len(a),len(b))
def candidates(t):
    if len(t)<4 or len(t)>40 or not connected(t) or norm(t[-1]['state_after'])!='no goals':return []
    usable=[]
    for j,r in enumerate(t):
        k=TACTIC.match(r['tactic']);a=sg(r['state_before']);b=sg(r['state_after'])
        if k and a and b and a[0]==b[0] and a[1]!=b[1]:usable.append((j,k[1],a[0],a[1],b[1]))
    out=[]
    for i,k,ctx,a,y in usable:
        rank=[]
        for j,f,d,u,z in usable:
            if j<=i or f!=k or d!=ctx or z in (a,y) or len(z)!=len(y):continue
            if abs(len(set(a)&set(y))-len(set(a)&set(z)))>1:continue
            same=Counter(y)==Counter(z)
            rank.append((same,j,z))
        if rank:
            same,j,z=sorted(rank,key=lambda q:(not q[0],q[1]))[0]
            out.append((k,a,y,z,same,j-i))
        if len(out)==3:break
    return out
def scope(p):
    check_source(p)
    train=set(); test=defaultdict(set); write={}; counts=defaultdict(Counter)
    for path,rs in select(p,SOURCE):
        assert path=='train'
        for n,f,t,c in valid(rs):
            dept=f.split('/')[1]; hold=dept in HELD
            d=dept if hold else 'fit'
            counts[d]['proofs in source']+=1
            cc=candidates(t)
            if not cc:continue
            counts[d]['roots with contrast']+=1
            for k,a,y,z,strict,delta in cc:
                root=(n,f)
                state=hashtext(repr((k,a)))
                dup=hashtext(repr((k,a,*sorted([y,z]))))
                row=(root,state,dup,k,a,y,z,strict,delta)
                if hold:
                    write.setdefault((d,root,state,dup),row)
                else:
                    train.add(state)
                    write.setdefault(('fit',root,state,dup),row)
    sigs=defaultdict(set);roots=defaultdict(set);stats=defaultdict(Counter);depts={}
    for (d,root,state,dup),row in write.items():
        if d!='fit' and state in train:counts[d]['exact query leak removed']+=1;continue
        if dup in sigs[d]:counts[d]['within group duplicates removed']+=1;continue
        sigs[d].add(dup)
        n,f=root;depts.setdefault(d,set()).add(f)
        _,_,_,k,a,y,z,is_strict,jump=row
        dy,dz=distances(a,y),distances(a,z)
        for mode in ('loose','strict') if is_strict else ('loose',):
            s=(d,mode);roots[s].add(root)
            q=stats[s];q['pairs']+=1
            q['later state at least 3 transitions away']+=int(jump>=3)
            for j,name in enumerate(('bag','token_jaccard','bigram','prefix')):
                q[name+' correct']+=int(dy[j]>dz[j]+1e-12)
                q[name+' ties']+=int(abs(dy[j]-dz[j])<1e-12)
    return dict(counts={k:dict(v) for k,v in counts.items()}, stats={
         d+'/'+m:{**c,'roots':len(roots[d,m]),'files_upper_bound':len(depts.get(d,()))}
         for (d,m),c in stats.items()},held_subjects=sorted(HELD),
        fit_admitted=False,input_sha256=digest(p),
        scope='official train only, subject withheld, exact state overlap checked, no model fit or tactic legality claim')
def check():
    assert sg('x : T\n⊢ x + x = x * 2')==('x : T',('x','+','x','=','x','*','2'))
    assert sg('case a\n⊢ x + x = x') is None
    assert distances(('a','b','x'),('a','b','y'))[2]>distances(('a','b','x'),('b','a','y'))[2]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,scope(a.source))
