"""Exact two-action oracle with revealed author labels/intermediate target for diagnosis only."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_registry_v297 import state_windows,visible
from audit_metamath_backward_v298 import pooltypes
from experiment_queue import atomic

def replay_known(goal,bridge,facts,types,r1,r2,hmap,ass,vs,dv):
    a,cap=action_sets(facts,types,(r1,),hmap,ass,vs,dv,bridge)
    if bridge not in a:return 'first incomplete' if cap else 'first missing'
    b,cap=action_sets(facts|{bridge},types,(r2,),hmap,ass,vs,dv,goal)
    if goal not in b:return 'second incomplete' if cap else 'second missing'
    return 'both verified'

def audit(p):
    ct=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def inspect(label,kind,proof,goal,m,active,hmap,ass,vs,dv):
        z=int(H(label)[:6],16)%64
        if z not in (9,10) or int(sha256(label.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=ct[kind]
        if c['attempted root']>=170:return
        c['attempted root']+=1
        tr=[]
        try:verify(proof,goal,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:c['source '+str(e)]+=1;return
        for _,k,j,r1,r2,need in state_windows(label,tr,active,hmap):
            root=tr[k][1]; facts=visible(label,tr,active,hmap,k,j,need)
            if not facts:continue
            key=H(tuple('@' if a in vs else a for a in root))
            if key in seen[kind,z]:continue
            seen[kind,z].add(key)
            prior=pooltypes(tr,active,hmap,j);ahead=pooltypes(tr,active,hmap,k+1)
            if len(prior)>260 or len(ahead)>300:c['type oracle cap']+=1;break
            a=replay_known(root,tr[j][1],facts,prior,r1,r2,hmap,ass,vs,dv)
            b=replay_known(root,tr[j][1],facts,ahead,r1,r2,hmap,ass,vs,dv)
            rows.append((kind,z,key,a,b,len(ahead-prior)));break
    x=read(p,inspector=inspect)
    block={(k,h) for k,z,h,a,b,g in rows if z==9};out=defaultdict(Counter)
    for k,z,h,a,b,g in rows:
        c=out[k+('/fit' if z==9 else '/hold')]
        if z==10 and (k,h) in block:c['cross split duplicates']+=1;continue
        c['roots']+=1;c['past '+a]+=1;c['type lookahead '+b]+=1
        c['newly verified with lookahead']+=int(a!='both verified' and b=='both verified')
        c['added type witness sum']+=g
    return dict(scope='revealed true author actions, intermediate and optional typed lookahead; oracle only',
         coverage={k:dict(c) for k,c in ct.items()},results={k:dict(c) for k,c in out.items()},
         source_sha256=x['source_sha256'],fit_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,audit(a.source))
