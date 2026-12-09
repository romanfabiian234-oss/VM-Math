"""Compare scoped bounded 3-action planner after lifting essential arity."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_three_action_v304 import slices,solve
from audit_metamath_backward_v298 import pooltypes
from audit_metamath_structural_v300 import Structural
from experiment_queue import atomic
def audit(p,*,factor=False):
    low=Structural(6 if factor else 3);high=Structural(6);cov=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def consume(n,k,proof,g,m,active,hmap,ass,vs,dv):
        a=int(H(n)[:6],16)%64
        if a not in ((27,28) if factor else (25,26)) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=cov[k]
        if c['attempted roots']>=175:return
        c['attempted roots']+=1
        t=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        for j,goal,early,shape,ids in slices(n,t,active,hmap,oracle=True):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[k,a]:continue
            seen[k,a].add(h)
            typed=pooltypes(t,active,hmap,j)
            if len(typed)>260:c['type cap']+=1;break
            low.extend(ass,hmap);high.extend(ass,hmap)
            b,f=solve(goal,early,typed,low,hmap,ass,vs,dv,3,target_first=not factor)
            d,q=solve(goal,early,typed,high,hmap,ass,vs,dv,3,target_first=True)
            src=max(sum(hmap[x][0]=='$e' for x in ass[t[i][0]][1]) for i in ids)
            rows.append((k,a,h,shape,src,b,f,d,q));break
    v=read(p,inspector=consume)
    first,second=(27,28) if factor else (25,26)
    con,trt=('source-order','target-first') if factor else ('arity3','arity6')
    purge={(k,h) for k,a,h,*_ in rows if a==first};z=defaultdict(Counter)
    for k,a,h,s,src,b,f,d,q in rows:
        c=z[k+('/fit' if a==first else '/held')]
        if a==second and (k,h) in purge:c['cross split templates removed']+=1;continue
        c['roots']+=1;c['source max arity '+str(src)]+=1
        c[con+' '+b]+=1;c[trt+' '+d]+=1
        c['extra extended completions']+=b=='unresolved' and d!='unresolved'
        c['lost when broadened']+=d=='unresolved' and b!='unresolved'
        for k,rr in [(con,f),(trt,q)]:
            for x,n in rr.items():c[k+' '+x]+=n
    return dict(scope='bounded equal-budget exact three-action capability; ground facts given, no author ids input',
         coverage={k:dict(c) for k,c in cov.items()},results={k:dict(c) for k,c in z.items()},
         source_sha256=v['source_sha256'],comparison='binding order' if factor else 'arity',fit_admitted=False)
def check():
    n=('a','b','c','d','e')
    h={k:('$f',('wff',k)) for k in n}
    h.update({i:('$e',('|-',z)) for i,z in zip('ABCD','abcd')})
    from itertools import combinations
    d=tuple(combinations(n[:4],2))
    a={'four':(('|-','e'),(*n,*'ABCD'),d)}
    p={v[1] for v in h.values() if v[0]=='$e'}
    t={('wff',(x,)) for x in n}
    g=('|-','e')
    assert g in action_sets(p,t,('four',),h,a,set(n),set(d),g,arity=6,target_first=True)[0]
    assert not action_sets(p,t,('four',),h,a,set(n),set(d),g,arity=3,target_first=True)[0]
    assert not action_sets(p-{('|-','a')},t,('four',),h,a,set(n),set(d),g,arity=6,target_first=True)[0]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--factor',action='store_true');p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source,factor=a.factor))
