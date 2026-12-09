"""Chronological whole-library candidate admission, no trained ranker or answer leakage."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,REG,action_sets
from experiment_queue import atomic

def state_windows(label,tr,active,hmap):
    known={hmap[h][1] for h in active if hmap[h][0]=='$e'}
    inventory=set(known); windows=[]
    for k,(last,g,s) in enumerate(tr):
        if g[0]!='|-':continue
        ancestry=[i for i,p in s if i>=0]
        if ancestry and len(g)<=92:
            j=max(ancestry);r,f,inp=tr[j]
            need={p for i,p in inp}|{p for a,p in s if a!=j}
            if f!=g and inp and f[0]=='|-' and max(map(len,[f,*need]))<=92 and 1<len(need)<=7:
                windows.append((H((label,g,k)),k,j,r,last,need))
        inventory.add(g)
    return sorted(windows)
def visible(label,tr,active,hmap,k,j,need):
    facts={hmap[h][1] for h in active if hmap[h][0]=='$e'}
    facts|={a for _,a,_ in tr[:j] if a[0]=='|-' and len(a)<=92}
    target=tr[k][1]
    if target in facts or not need<=facts:return
    return frozenset(need|set(sorted(facts-need,key=lambda q:H((label,q)))[:5]))

class Registry:
    def __init__(self):
        self.prev=0;self.entries=[];self.by=defaultdict(set);self.seen=[]
    def extend(self,ass,hmap):
        # Read only newly declared entries; callback receives dictionary before target is added.
        allnames=list(ass)
        for name in allnames[self.prev:]:
            t,labels,_=ass[name]
            if t[0]!='|-':continue
            es=[hmap[x][1] for x in labels if hmap[x][0]=='$e']
            if not 1<=len(es)<=3 or max(map(len,[t,*es]))>92:continue
            vs={hmap[x][1][1] for x in labels if hmap[x][0]=='$f'}
            allconst=lambda x:frozenset(i for i in x if i not in vs and i not in ('|-','(',')'))
            g=allconst(t);f=frozenset().union(*(allconst(x) for x in es))
            idx=len(self.entries)
            self.entries.append((name,g,f,len(t),len(es)))
            for s in g|f:self.by[s].add(idx)
        self.prev=len(allnames)
    def top(self,target,facts,vs):
        gs=set(target)-vs-{'|-','(',')'}
        fs=set().union(*(set(x) for x in facts))-vs-{'|-','(',')'}
        possible=set().union(*(self.by[x] for x in gs|fs)) if gs|fs else set()
        if not possible:return tuple(a[0] for a in self.entries[:24])
        def sim(a,b):return len(a&b)/max(1,len(a|b))
        def key(i):
            _,g,f,l,k=self.entries[i]
            return (-2.0*sim(g,gs)-sim(f,fs),abs(l-len(target)),k,i)
        return tuple(self.entries[i][0] for i in sorted(possible,key=key)[:24])
def audit(p):
    r=Registry();ct=defaultdict(Counter);considered=[];used=defaultdict(set)
    def inspect(label,kind,proof,goal,m,active,hmap,ass,vs,dv):
        b=int(H(label)[:6],16)%64
        if b not in (5,6) or int(sha256(label.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=ct[kind]
        if c['attempted root']>=180:return
        c['attempted root']+=1
        trace=[]
        try:verify(proof,goal,m,set(active),hmap,ass,vs,dv,trace=trace)
        except ProofError as e:c['source '+str(e)]+=1;return
        c['author accepted']+=1
        for _,k,j,r1,r2,need in state_windows(label,trace,active,hmap):
            pool=visible(label,trace,active,hmap,k,j,need)
            if pool is None:continue
            g=trace[k][1];key=H(tuple(v if v not in vs else '@' for v in g))
            if key in used[kind,b]:continue
            used[kind,b].add(key)
            r.extend(ass,hmap); top=r.top(g,pool,vs)
            oldest=tuple(x[0] for x in r.entries[:24])
            target=frozenset((r1,r2))
            hit=target<=set(top)
            row={'fixed both':target<=set(REG),'retrieved both':hit,'raw first both':target<=set(oldest)}
            if hit:
                typed={(x[0],x[1:]) for _,x,_ in trace[:j] if x[0] in ('wff','class','setvar') and len(x)<=92}
                typed.update((hmap[h][1][0],hmap[h][1][1:]) for h in active if hmap[h][0]=='$f')
                if len(typed)<=260:
                    a,cap=action_sets(pool,typed,top,hmap,ass,vs,dv,g)
                    row['search input cap']=cap
                    if g in a:row['one action shortcut']=True
                    elif not cap and a:
                        row['typed first available']=trace[j][1] in a
                        for f in sorted(a,key=lambda f:(-len(set(f)&set(g))/max(1,len(set(f)|set(g))),len(f),f))[:8]:
                            z,_=action_sets(pool|{f},typed,top,hmap,ass,vs,dv,g)
                            if g in z:row['exact two action solved']=True;break
            considered.append((kind,b,key,row));break
    s=read(p,inspector=inspect)
    fit={(k,h) for k,b,h,x in considered if b==5}
    out=defaultdict(Counter)
    for k,b,h,x in considered:
        t=k+('/fit' if b==5 else '/hold');d=out[t]
        if b==6 and (k,h) in fit:d['cross split template removed']+=1;continue
        d['roots']+=1
        for q,v in x.items():d[q]+=int(v)
    return dict(scope='proof-derived goal slices, chronological vocabulary rank plus limited exact search where both authored rules retrieved',
      coverage={k:dict(c) for k,c in ct.items()},results={k:dict(c) for k,c in out.items()},
      source_sha256=s['source_sha256'],fit_admitted=False)
def check():
    r=Registry();h={'wa':('$f',('wff','a')),'h':('$e',('|-','P','a'))}
    r.extend({'foo':(('|-','Q','a'),('wa','h'),())},h)
    assert r.top(('|-','Q','a'),{('|-','P','a')},{'a'})==('foo',)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
