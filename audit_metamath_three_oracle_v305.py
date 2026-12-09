"""Gold-stage oracle used only to attribute search bottlenecks."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_three_action_v304 import slices
from audit_metamath_backward_v298 import pooltypes
from experiment_queue import atomic
def oracle(tr,stages,early,typed,hmap,ass,vs,dv):
    kept=early
    for j,i in enumerate(stages,1):
        name,g,_=tr[i]
        r,c=action_sets(kept,typed,(name,),hmap,ass,vs,dv,g)
        if g not in r:return f'stage {j} '+('capped' if c else 'missing')
        kept=kept|{g}
    return 'three verified'
def audit(p):
    cov=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def inspect(n,kind,proof,g,m,active,hmap,ass,vs,dv):
        q=int(H(n)[:6],16)%64
        if q not in (21,22) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=cov[kind]
        if c['attempted']>=175:return
        c['attempted']+=1
        tr=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:c['source '+str(e)]+=1;return
        for k,goal,known,shape,ids in slices(n,tr,active,hmap,oracle=True):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[kind,q]:continue
            seen[kind,q].add(h)
            t=pooltypes(tr,active,hmap,k);z=pooltypes(tr,active,hmap,ids[-1]+1)
            if len(t)>260 or len(z)>300:c['typing cap']+=1;break
            a=oracle(tr,ids,known,t,hmap,ass,vs,dv);b=oracle(tr,ids,known,z,hmap,ass,vs,dv)
            rows.append((kind,q,h,shape,a,b,len(z-t)));break
    a=read(p,inspector=inspect)
    purge={(k,h) for k,q,h,*_ in rows if q==21};out=defaultdict(Counter)
    for k,q,h,s,a1,b,z in rows:
        c=out[k+('/fit' if q==21 else '/held')]
        if q==22 and (k,h) in purge:c['cross split template removed']+=1;continue
        c['roots']+=1;c['source '+s]+=1;c['prior '+a1]+=1;c['type oracle '+b]+=1
        c['rescued by revealed types']+=a1!='three verified' and b=='three verified'
        c['new typed witnesses total']+=z
    return dict(scope='known author actions and each intermediate goal; not autonomous score',
       coverage={k:dict(c) for k,c in cov.items()},results={k:dict(c) for k,c in out.items()},
       source_sha256=a['source_sha256'],fit_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,audit(a.source))
