"""Count prior verified source actions and test causal ranking in exact search."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H
from audit_metamath_three_action_v304 import slices,solve
from audit_metamath_backward_v298 import pooltypes
from audit_metamath_structural_v300 import Structural,compatible
from experiment_queue import atomic
REL=frozenset(('=','<','<.','<->','->','e.','C_','=/=','/\\','\\/','~P','|-'))
def rel(g):
    return tuple(sorted(set(g)&REL))
class Informed(Structural):
    def __init__(self):
        super().__init__(6);self.global_prior=Counter();self.context=defaultdict(Counter)
    def add(self,t):
        for name,goal,z in t:
            if z and goal[0]=='|-':
                self.global_prior[name]+=1;self.context[rel(goal)][name]+=1
    def rank(self,g,facts,vs,missing=1):
        tg=set(g);fs=tuple((p,set(p)) for p in sorted(facts));rank=[];q=self.context.get(rel(g),{})
        for n,sg,ps,i in self.records:
            if not compatible(sg,g,tg):continue
            count=sum(any(compatible(s,p,w) for p,w in fs) for s in ps)
            if count+missing<len(ps):continue
            # Same support-rank first; modest frequency preference only after that.
            power=(q.get(n,0)*3+self.global_prior.get(n,0)).bit_length()
            rank.append((len(ps)-count,-power,-len(sg[3]),-len(sg[1]),-len(sg[2]),abs(len(sg[0])-len(g)),i,n))
        rank.sort()
        return tuple(r[-1] for r in rank[:24])
def audit(p):
    structural=Structural(6);prior=Informed();cov=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def consume(n,k,proof,g,m,active,hmap,ass,vs,dv):
        a=int(H(n)[:6],16)%64
        if a not in (33,34,35,36) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=cov[k];kind='training' if a in (33,34) else 'test'
        if c[kind+' attempted']>=175:return
        c[kind+' attempted']+=1
        t=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        if kind=='training':
            c['prior proof roots used']+=1;prior.add(t);return
        for j,goal,early,shape in slices(n,t,active,hmap):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[k,a]:continue
            seen[k,a].add(h)
            ty=pooltypes(t,active,hmap,j)
            if len(ty)>260:c['type cap']+=1;break
            structural.extend(ass,hmap);prior.extend(ass,hmap)
            x,s=solve(goal,early,ty,structural,hmap,ass,vs,dv,3,target_first=True)
            y,e=solve(goal,early,ty,prior,hmap,ass,vs,dv,3,target_first=True)
            rows.append((k,a,h,shape,x,s,y,e));break
    z=read(p,inspector=consume)
    block={(k,h) for k,a,h,*_ in rows if a==35};c=defaultdict(Counter)
    for k,a,h,s,x,f,y,e in rows:
        q=c[k+('/scope-a' if a==35 else '/scope-b')]
        if a==36 and (k,h) in block:q['duplicate template']+=1;continue
        q['roots']+=1;q['source '+s]+=1;q['structural '+x]+=1;q['prior '+y]+=1
        q['prior only verified']+=x=='unresolved' and y!='unresolved'
        q['structural only verified']+=x!='unresolved' and y=='unresolved'
        for k,st in [('structural',f),('prior',e)]:
            for u,v in st.items():q[k+' '+u]+=v
    return dict(scope='same held exact proof tasks, earlier source proofs only in rule prior, no gold test routes',
        coverage={k:dict(v) for k,v in cov.items()},results={k:dict(v) for k,v in c.items()},
        prior_labels=len(prior.global_prior),prior_steps=sum(prior.global_prior.values()),
        source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    a=Informed();a.add([('q',('|-','a','=','b'),((0,('|-','C')),))])
    assert a.global_prior['q']==1 and a.context[('=','|-')]['q']==1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
