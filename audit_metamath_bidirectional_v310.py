"""Forward verified bridge plus exact backward proof search, all facts accounted."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_three_action_v304 import slices,solve,order,sim
from audit_metamath_backward_v298 import pooltypes,obligations,edge
from audit_metamath_structural_v300 import Structural,compatible
from experiment_queue import atomic

class Bin(Structural):
    def active(self,g,facts):
        f=[(x,set(x)) for x in sorted(facts)]
        gt=set(g);r=[]
        for n,sg,ps,i in self.records:
            k=[sum(compatible(tag,x,xs) for x,xs in f) for tag in ps]
            if not all(k):continue
            # Candidate action supported by current facts before it is invited into the exact matcher.
            r.append((max(k),sum(k),-len(sg[3]&gt),len(ps),abs(len(sg[0])-len(g)),i,n))
        r.sort()
        return tuple(x[-1] for x in r[:24])

def bridge(g,fs,ty,reg,hmap,ass,vs,dv):
    stat=Counter()
    def back(g,f):
        stat['backward calls']+=1
        x,d,c=obligations(g,f,ty,reg.top(g,f,vs),hmap,ass,vs,dv,arity=6,order_support=True)
        stat['backward matcher caps']+=c
        return x,d
    def one(q,f,bank=False):
        if stat['forward calls']>=12:return None
        stat['forward calls']+=1
        names=reg.active(g,f) if bank else reg.rank(q,f,vs,missing=0)
        a,c=action_sets(f,ty,names,hmap,ass,vs,dv,q,arity=6,target_first=not bank)
        stat['forward matcher caps']+=int(c)
        return a
    direct,k=back(g,fs)
    if k:return 'one',stat
    for q in order(direct,fs,g)[:2]:
        if q in one(q,fs):
            n,p,d=direct[q]
            assert all(x in fs|{q} for x in p)
            assert edge(n,ass,hmap,p,d,vs,dv)==g
            return 'two',stat
    forward=one(g,fs,True)
    assert forward is not None
    if g in forward:return 'one bank',stat
    stat['independently verified forward suggestions']=len(forward)
    candidates=sorted(forward,key=lambda q:(q not in direct,-sim(q,g),-max(sim(q,x) for x in fs),len(q),q))
    for f in candidates[:4]:
        if stat['forward calls']>=12 or stat['backward calls']>=5:stat['frontier budget']+=1;break
        if f in direct:
            n,p,d=direct[f]
            assert all(x in fs|{f} for x in p) and edge(n,ass,hmap,p,d,vs,dv)==g
            return 'two',stat
        add=fs|{f}
        a,d=back(g,add)
        if d:return 'two',stat
        for q in order(a,add,g)[:2]:
            x=one(q,add)
            if x is None:break
            if q in x:
                n,p,z=a[q]
                assert all(x in add|{q} for x in p)
                assert edge(n,ass,hmap,p,z,vs,dv)==g
                return 'at most three bridge',stat
    return 'unresolved',stat

def audit(p):
    r=Bin(6);c=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def get(n,k,proof,g,m,active,hmap,ass,vs,dv):
        z=int(H(n)[:6],16)%64
        if z not in (31,32) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        a=c[k]
        if a['attempted']>=165:return
        a['attempted']+=1
        tr=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:a['replay '+str(e)]+=1;return
        for j,goal,known,shape in slices(n,tr,active,hmap):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[k,z]:continue
            seen[k,z].add(h)
            ty=pooltypes(tr,active,hmap,j)
            if len(ty)>260:a['typing cap']+=1;break
            r.extend(ass,hmap)
            x,s=solve(goal,known,ty,r,hmap,ass,vs,dv,3,target_first=True)
            y,t=bridge(goal,known,ty,r,hmap,ass,vs,dv)
            rows.append((k,z,h,shape,x,s,y,t));break
    p=read(p,inspector=get)
    first={(k,h) for k,z,h,*_ in rows if z==31};out=defaultdict(Counter)
    for k,z,h,shape,x,s,y,t in rows:
        a=out[k+('/fit' if z==31 else '/held')]
        if z==32 and (k,h) in first:a['cross split templates']+=1;continue
        a['roots']+=1;a['source '+shape]+=1;a['backward '+x]+=1;a['bridge '+y]+=1
        a['bridge unique verified']+=y!='unresolved' and x=='unresolved'
        a['backward unique verified']+=x!='unresolved' and y=='unresolved'
        for k,z in [('backward',s),('bridge',t)]:
            for u,kc in z.items():a[k+' '+u]+=kc
    return dict(scope='known proof boundary given; bounded forward-bank and backward exact replay, not proof minimality',
       coverage={k:dict(v) for k,v in c.items()},results={k:dict(v) for k,v in out.items()},
       source_sha256=p['source_sha256'],fit_admitted=False)
def check():
    a=Bin(6);h={'wp':('$f',('wff','p')),'h':('$e',('|-','A','p'))};a.extend({'q':(('|-','B','p'),('wp','h'),())},h)
    assert a.active(('|-','C','X'),{('|-','A','X')})==('q',)
    assert not a.active(('|-','C','X'),{('|-','Z','X')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
