"""Budgeted backward 3-action proof plans from known earlier exact facts."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_backward_v298 import obligations,edge,pooltypes
from audit_metamath_structural_v300 import Structural
from experiment_queue import atomic

def slices(n,t,active,hmap,*,oracle=False):
    known={hmap[x][1] for x in active if hmap[x][0]=='$e'}
    order=sorted((H((n,i,g)),i) for i,(_,g,_) in enumerate(t) if g[0]=='|-' and len(g)<=92)
    for _,i in order:
        end=t[i][1]; parents={j for j,g in t[i][2] if j>=0}
        if not parents:continue
        j=max(parents)
        earlier=(parents|{k for k,g in t[j][2] if k>=0})-{j}
        if not earlier:continue
        k=max(earlier);ids={i,j,k}
        external=set()
        bad=False
        for z in ids:
            for w,g in t[z][2]:
                if w in ids:continue
                if w>=k or len(g)>92:bad=True;break
                external.add(g)
        if bad or not 2<=len(external)<=9:continue
        if len({t[z][1] for z in ids})!=3:continue
        prior=known|{g for _,g,_ in t[:k] if g[0]=='|-' and len(g)<=92}
        if prior&{t[z][1] for z in ids}:continue
        assert external<=prior
        early=frozenset(external|set(sorted(prior-external,key=lambda g:H((n,g)))[:5]))
        branch=k in parents and k not in {w for w,_ in t[j][2]}
        data=k,end,early,'branch' if branch else 'chain'
        yield (*data,tuple(sorted(ids))) if oracle else data

def sim(x,g):
    a,b=set(x),set(g);return len(a&b)/max(1,len(a|b))
def order(qs,fs,g):
    def key(q):
        return (-max(sim(q,f) for f in fs),-sim(q,g),len(q),q)
    return sorted(qs,key=key)

def solve(goal,facts,typed,registry,hmap,ass,vs,dv,depth,prefer='mixed',*,target_first=False,free_terms=0):
    stat=Counter();cache={}
    def one(q,f):
        key=(q,f)
        if key in cache:return cache[key]
        if stat['forward calls']>=12:stat['frontier calls skipped']+=1;return False
        stat['forward calls']+=1
        rules=registry.rank(q,f,vs,missing=0)
        x,c=action_sets(f,typed,rules,hmap,ass,vs,dv,q,arity=registry.arity,target_first=target_first)
        stat['forward matcher caps']+=int(c)
        cache[key]=q in x
        return cache[key]
    def back(q,f,e):
        if stat['backward calls']>=5:stat['backward call skipped']+=1;return {},0
        stat['backward calls']+=1
        names=registry.rank(q,f,vs,missing=e)
        x,d,c=obligations(q,f,typed,names,hmap,ass,vs,dv,miss_limit=e,arity=registry.arity,order_support=target_first,free_terms=free_terms,telemetry=stat)
        stat['backward matcher caps']+=c
        stat['candidate obligations']+=len(x)
        return x,d
    def finish(q,r,f):
        name,p,d=r
        assert all(x in f for x in p)
        assert edge(name,ass,hmap,p,d,vs,dv)==q
    base,oneback=back(goal,facts,1)
    if oneback:return 'one',stat
    options=order(base,facts,goal)
    initial=len(options) if depth==2 else (3 if prefer=='mixed' else 1 if prefer=='branch' else 7)
    for q in options[:initial]:
        if one(q,facts):
            finish(goal,base[q],facts|{q});return 'two',stat
    if depth==2:
        if stat['forward calls']>=12 and len(options)>12:stat['frontier incomplete']+=1
        return 'unresolved',stat
    branch,d=back(goal,facts,2)
    if d:return 'one',stat
    pairs=[a for a in branch if len(a)==2]
    pairs.sort(key=lambda a:(-sum(max(sim(x,f) for f in facts) for x in a),sum(map(len,a)),a))
    singles=order({q[0] for q in branch if len(q)==1}|set(options),facts,goal)
    schedule=[]
    for j in range(max(len(singles),len(pairs))):
        modes=('pair','chain') if prefer=='branch' else ('chain','pair') if prefer=='mixed' else ('chain','chain','pair')
        for k in dict.fromkeys(modes):
            seq=pairs if k=='pair' else singles
            if j<len(seq):schedule.append((k,seq[j]))
    for mode,key in schedule:
        if stat['forward calls']>=12:stat['frontier incomplete']+=1;break
        if mode=='pair':
            a,b=key
            for x,y in ((a,b),(b,a)):
                if one(x,facts) and one(y,facts|{x}):
                    finish(goal,branch[key],facts|{x,y});return 'three branch',stat
        else:
            q=key;r=base.get(q,branch.get((q,)))
            if one(q,facts):
                finish(goal,r,facts|{q});return 'two',stat
            sub,d=back(q,facts,1)
            if d:
                finish(goal,r,facts|{q});return 'two',stat
            for p in order(sub,facts,q)[:3]:
                if p==goal or p==q:continue
                if one(p,facts):
                    finish(q,sub[p],facts|{p});finish(goal,r,facts|{q});return 'three chain',stat
    return 'unresolved',stat
def audit(p):
    reg=Structural();ctr=defaultdict(Counter);seen=defaultdict(set);rows=[]
    def consume(n,kind,proof,g,m,active,hmap,ass,vs,dv):
        a=int(H(n)[:6],16)%64
        if a not in (19,20) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=ctr[kind]
        if c['checked roots']>=182:return
        c['checked roots']+=1
        t=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        c['verified authored source']+=1
        for k,goal,known,shape in slices(n,t,active,hmap):
            h=H(tuple('@' if x in vs else x for x in goal))
            if h in seen[kind,a]:continue
            seen[kind,a].add(h)
            typed=pooltypes(t,active,hmap,k)
            if len(typed)>260:c['typing cap']+=1;break
            reg.extend(ass,hmap)
            a2,c2=solve(goal,known,typed,reg,hmap,ass,vs,dv,2)
            a3,c3=solve(goal,known,typed,reg,hmap,ass,vs,dv,3)
            rows.append((kind,a,h,shape,a2,c2,a3,c3))
            break
    z=read(p,inspector=consume)
    block={(k,h) for k,a,h,*_ in rows if a==19};out=defaultdict(Counter)
    for k,a,h,shape,b,c,d,e in rows:
        g=out[k+('/fit' if a==19 else '/held')]
        if a==20 and (k,h) in block:g['old goal templates removed']+=1;continue
        g['roots']+=1;g['source '+shape]+=1;g['shallow '+b]+=1;g['extended '+d]+=1
        g['new three without observed shorter']+=int(b=='unresolved' and d.startswith('three'))
        g['shallower only']+=int(b!='unresolved' and d=='unresolved')
        for name,x in [('shallow',c),('extended',e)]:
            for q,y in x.items():g[name+' '+q]+=y
    return dict(scope='both bounded planners verified exact proofs; independent source root hashes but shared library; conditional on supplied facts',
       coverage={k:dict(v) for k,v in ctr.items()},results={k:dict(v) for k,v in out.items()},
       source_sha256=z['source_sha256'],fit_admitted=False)
def check():
    from audit_metamath_backward_v298 import check as sh
    sh()
    h={'wp':('$f',('wff','p')),'wq':('$f',('wff','q')),'wr':('$f',('wff','r')),
       'h1':('$e',('|-','p','->','q')),'h2':('$e',('|-','q','->','r'))}
    d={'syl':(('|-','p','->','r'),('wp','wq','wr','h1','h2'),())}
    reg=Structural();reg.extend(d,h)
    f=frozenset(('|-',a,'->',b) for a,b in zip('ABCD','BCDE'));g=('|-','A','->','E')
    get=lambda dep:solve(g,f,{('wff',(s,)) for s in 'ABCDE'},reg,h,d,set('ABCDE'),set(),dep)[0]
    assert get(2)=='unresolved' and get(3)=='three chain'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
