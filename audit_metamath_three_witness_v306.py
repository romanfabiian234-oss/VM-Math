"""Availability diagnostic using authentic declared proof bindings, no autonomous score."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_three_action_v304 import slices
from audit_metamath_backward_v298 import pooltypes,edge
from experiment_queue import atomic
def diag(ids,tr,moves,prev,typed,late,hmap,ass,vs,dv):
    ct=Counter();verified=0;normal=0
    for i in ids:
        n,g,_=tr[i];ss=moves[i]
        d={s[1]:a[1:] for k,s,a in ss if k=='$f'}
        t={(a[0],a[1:]) for k,s,a in ss if k=='$f'}
        es=tuple(a for k,s,a in ss if k=='$e')
        assert edge(n,ass,hmap,es,d,vs,dv)==g
        ct['author tuple checked exactly']+=1
        if not set(es)<=prev:ct['essential unavailable']+=1
        if t-typed:ct['prior type missing']+=1
        if t-late:ct['even author-lookahead type missing']+=1
        if len(es)>3 or not es:ct['unsupported essential arity']+=1
        if len(g)>92 or any(len(x)>92 for x in es):ct['oversized action']+=1
        can=set(es)<=prev and t<=typed
        if can:verified+=1
        if can and 1<=len(es)<=3 and len(g)<=92:
            a,c=action_sets(prev,typed,(n,),hmap,ass,vs,dv,g)
            if g in a:normal+=1
            elif c:ct['legal bounded-matcher cap']+=1
            else:ct['legal uncapped matcher miss']+=1
        # The next step's available premise is author-verified recognition, not prediction.
        prev=prev|{g}
    ct['all three authentic tuples with prior types']+=int(verified==3)
    ct['all three bounded matcher sols oracle']+=int(normal==3)
    return ct
def audit(p):
    out=defaultdict(Counter);cov=defaultdict(Counter);seen=defaultdict(set)
    def inspect(n,k,proof,g,m,active,hmap,ass,vs,dv):
        r=int(H(n)[:6],16)%64
        if r not in (23,24) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        a=cov[k]
        if a['attempted']>=160:return
        a['attempted']+=1
        tr=[];mv=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=tr,typed_flow=mv)
        except ProofError as e:a['replay '+str(e)]+=1;return
        for j,goal,prev,style,ids in slices(n,tr,active,hmap,oracle=True):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[k,r] or r==24 and h in seen[k,23]:continue
            seen[k,r].add(h)
            ty=pooltypes(tr,active,hmap,j);late=pooltypes(tr,active,hmap,ids[-1]+1)
            if len(ty)>260:a['typing cap']+=1;break
            z=out[k+('/early' if r==23 else '/late')]
            z['roots']+=1;z['cut '+style]+=1;z.update(diag(ids,tr,mv,prev,ty,late,hmap,ass,vs,dv));break
    q=read(p,inspector=inspect)
    return dict(scope='exact source-clause and substitution oracle, checks data scope rather than autonomous solves',
      coverage={k:dict(c) for k,c in cov.items()},results={k:dict(c) for k,c in out.items()},source_sha256=q['source_sha256'],
      fit_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,audit(a.source))
