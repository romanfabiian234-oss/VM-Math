"""Bounded witnessed free parameter ablation, exact formerly unbound obligations."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H
from audit_metamath_three_action_v304 import slices,solve
from audit_metamath_backward_v298 import pooltypes,obligations
from audit_metamath_structural_v300 import Structural
from experiment_queue import atomic
def audit(p):
    reg=Structural(6);cov=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def consume(n,k,proof,g,m,active,hmap,ass,vs,dv):
        a=int(H(n)[:6],16)%64
        if a not in (29,30) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=cov[k]
        if c['attempted roots']>=170:return
        c['attempted roots']+=1
        t=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        for j,goal,early,shape in slices(n,t,active,hmap):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[k,a]:continue
            seen[k,a].add(h)
            ty=pooltypes(t,active,hmap,j)
            if len(ty)>260:c['type cap']+=1;break
            reg.extend(ass,hmap)
            b,x=solve(goal,early,ty,reg,hmap,ass,vs,dv,3,target_first=True)
            d,y=solve(goal,early,ty,reg,hmap,ass,vs,dv,3,target_first=True,free_terms=4)
            rows.append((k,a,h,shape,b,x,d,y));break
    v=read(p,inspector=consume)
    purge={(k,h) for k,a,h,*_ in rows if a==29};z=defaultdict(Counter)
    for k,a,h,shape,b,x,d,y in rows:
        g=z[k+('/fit' if a==29 else '/held')]
        if a==30 and (k,h) in purge:g['old goal template']+=1;continue
        g['roots']+=1;g['source '+shape]+=1;g['strict '+b]+=1;g['enumerated '+d]+=1
        g['extra verified']+=b=='unresolved' and d!='unresolved'
        g['lost with enumeration']+=d=='unresolved' and b!='unresolved'
        g['enumerated any known binding']+=bool(y['tried past free binding'])
        for k,st in [('strict',x),('enumerated',y)]:
            for q,n in st.items():g[k+' '+q]+=n
    return dict(scope='typed past-witness enumeration versus fully constrained binding; both bounded exact search with inputs given',
       coverage={k:dict(c) for k,c in cov.items()},results={k:dict(c) for k,c in z.items()},
       source_sha256=v['source_sha256'],fit_admitted=False)
def check():
    a={'syl':(('|-','p','->','r'),('p','q','r','h','i'),())}
    h={k:('$f',('wff',k)) for k in ('p','q','r')}
    h.update({'h':('$e',('|-','p','->','q')),'i':('$e',('|-','q','->','r'))})
    g=('|-','A','->','C');t={('wff',(z,)) for z in 'ABC'}
    z=(('|-','A','->','B'),('|-','B','->','C'))
    a0=obligations(g,set(),t,('syl',),h,a,set('ABC'),set(),miss_limit=2,arity=6)[0]
    a1=obligations(g,set(),t,('syl',),h,a,set('ABC'),set(),miss_limit=2,arity=6,free_terms=4)[0]
    assert not a0 and tuple(sorted(z)) in a1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
