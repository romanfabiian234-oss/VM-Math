"""Necessary literal-pattern compatibility prefilter, followed by exact validator."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H
from audit_metamath_registry_v297 import Registry,state_windows,visible
from audit_metamath_backward_v298 import solve,pooltypes
from experiment_queue import atomic

def compile(t,vs):
    p=tuple(None if x in vs else x for x in t)
    # Leading/trailing runs enforce anchoring; part order stays literal.
    cut=next((i for i,x in enumerate(p) if x is None),len(p))
    end=next((i for i,x in enumerate(reversed(p)) if x is None),len(p))
    return p,p[:cut],p[len(p)-end:] if end else (),frozenset(x for x in p if x is not None)
def compatible(sig,s,ss):
    p,pre,post,const=sig
    if len(p)>len(s) or const-ss or tuple(s[:len(pre)])!=pre or post and tuple(s[-len(post):])!=post:return False
    if None not in p:return tuple(s)==p
    if len(p)==len(s):return all(a is None or a==b for a,b in zip(p,s))
    j=0
    for x in p:
        if x is None:j+=1
        else:
            while j<len(s) and s[j]!=x:j+=1
            if j==len(s):return False
            j+=1
    return True
class Structural:
    def __init__(self,arity=3):
        self.records=[];self.prev=0;self.arity=arity
    def extend(self,ass,hmap):
        kn=list(ass)
        for i,n in enumerate(kn[self.prev:],self.prev):
            g,hs,_=ass[n]
            if g[0]!='|-':continue
            p=tuple(hmap[k][1] for k in hs if hmap[k][0]=='$e')
            if not 1<=len(p)<=self.arity or max(map(len,[g,*p]))>92:continue
            vs={hmap[h][1][1] for h in hs if hmap[h][0]=='$f'}
            sig=compile(g,vs);es=tuple(compile(q,vs) for q in p)
            self.records.append((n,sig,es,i))
        self.prev=len(kn)
    def top(self,g,facts,vs):
        return self.rank(g,facts,vs)
    def rank(self,g,facts,vs,missing=1):
        tg=set(g); facts=tuple((p,set(p)) for p in sorted(facts))
        rank=[]
        for n,sg,ps,i in self.records:
            if not compatible(sg,g,tg):continue
            count=sum(any(compatible(s,p,w) for p,w in facts) for s in ps)
            if count+missing<len(ps):continue
            # Prefer actually activatable essentials, then more exact target structure.
            rank.append((len(ps)-count,-len(sg[3]),-len(sg[1]),-len(sg[2]),abs(len(sg[0])-len(g)),i,n))
        rank.sort()
        return tuple(r[-1] for r in rank[:24])

def audit(p):
    a=Registry();b=Structural();c=defaultdict(Counter);rows=[];same=defaultdict(set)
    def take(n,k,proof,goal,m,active,hmap,ass,vs,dv):
        r=int(H(n)[:6],16)%64
        if r not in (11,12) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        t=c[k]
        if t['attempted']>=165:return
        t['attempted']+=1
        tr=[]
        try:verify(proof,goal,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:t['replay '+str(e)]+=1;return
        for _,ix,j,r1,r2,need in state_windows(n,tr,active,hmap):
            facts=visible(n,tr,active,hmap,ix,j,need)
            if not facts:continue
            g=tr[ix][1];h=H(tuple('@' if x in vs else x for x in g))
            if h in same[k,r]:continue
            same[k,r].add(h)
            ty=pooltypes(tr,active,hmap,j)
            if len(ty)>260:t['type cap']+=1;break
            a.extend(ass,hmap);b.extend(ass,hmap)
            x=solve(n,g,facts,ty,a,hmap,ass,vs,dv);y=solve(n,g,facts,ty,b,hmap,ass,vs,dv)
            rows.append((k,r,h,x,y));break
    z=read(p,inspector=take)
    block={(k,h) for k,r,h,_,_ in rows if r==11};out=defaultdict(Counter)
    for k,r,h,a,b in rows:
        t=k+('/fit' if r==11 else '/hold');g=out[t]
        if r==12 and (k,h) in block:g['cross split duplicates']+=1;continue
        g['roots']+=1
        for name,v in [('lexical',a),('structural',b)]:
            g[name+' direct']+=v['direct']
            g[name+' has obligations']+=bool(v.get('obligations'))
            g[name+' exact two action solved']+=bool(v.get('verified two-action solution'))
        g['both two action solved']+=bool(a.get('verified two-action solution') and b.get('verified two-action solution'))
    return dict(scope='same independently sampled problems; prior-rule lexical versus necessary structural retrieval; both exact checked',
       coverage={k:dict(v) for k,v in c.items()},results={k:dict(v) for k,v in out.items()},
       source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    a=compile(('|-','(','x','-','y',')','=','z'),{'x','y','z'})
    b=('|-','(','A','+','B','-','C',')','=','D')
    w=('|-','(','A','+','B',')','=','D')
    assert compatible(a,b,set(b)) and not compatible(a,w,set(w))
    s=Structural();h={'wp':('$f',('wff','p')),'e':('$e',('|-','A','p'))};s.extend({'q':(('|-','B','p'),('wp','e'),())},h)
    assert s.top(('|-','B','C'),{('|-','A','C')},{'C'})==('q',)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
