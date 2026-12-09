"""Bounded exact two-action search; no hidden route is fed to the search."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,subst,ProofError
from experiment_queue import atomic
REG=('ax-mp','mpd','syl','syl5','syl6','biimpi','biimpri','sylbi','sylbir','syl2anc','eqtri','eqcomi','eqtrd','eqcomd')
def H(x):return sha256(repr(x).encode()).hexdigest()
class Budget(Exception):pass
def action_sets(facts,typed,registry,hmap,ass,vs,dv,goal,*,arity=3,target_first=False):
    level=0;edges={}
    def step():
        nonlocal level
        level+=1
        if level>5000:raise Budget
    type_index=defaultdict(list)
    for typ,s in sorted(typed):
        if s:type_index[typ,s[0]].append(s)
    fixes=sorted(facts); fact_tokens={f:set(f) for f in fixes}
    def match(p,t,vt,d,i=0,k=0):
        step()
        if i==len(p):
            if k==len(t):yield d
            return
        if k==len(t):return
        a=p[i]
        if a not in vt:
            if a==t[k]:yield from match(p,t,vt,d,i+1,k+1)
        elif a in d:
            v=d[a]
            if t[k:k+len(v)]==v:yield from match(p,t,vt,d,i+1,k+len(v))
        else:
            for v in type_index.get((vt[a],t[k]),()):
                if t[k:k+len(v)]==v:
                    yield from match(p,t,vt,{**d,a:v},i+1,k+len(v))
    def fill(vt,d,needed=None):
        step()
        missing=tuple(x for x in vt if x not in d)
        if not missing:yield d;return
        if not needed:return # no invented substitutions unbound by inputs and (fixed) goal
        yield from match(needed[0],needed[1],vt,d)
    def solve_inputs(ps,vt,d,prior):
        if not ps:yield d,prior;return
        for f in fixes:
            if len(f)>92:continue
            for b in match(ps[0],f,vt,d):
                yield from solve_inputs(ps[1:],vt,b,(*prior,f))
    def certificate(rule,t,labels,assign,rs):
        known=dict();seq=[];j=0
        for name in labels:
            k,h=hmap[name]
            if k=='$f':params=(h[0],*assign[h[1]])
            else:
                params=rs[j];j+=1
            a='@'+str(len(seq))
            known[a]=('$e',params);seq.append(a)
        # Inputs and types already verified before this step. Verify all mandatory substitutions again.
        verify((*seq,rule),t,(),set(seq),{**{n:hmap[n] for n in labels},**known},{rule:ass[rule]},vs,dv)
    capped=False
    try:
        for name in registry:
            t,hs,_=ass[name]
            if t[0]!='|-':continue
            vt={hmap[n][1][1]:hmap[n][1][0] for n in hs if hmap[n][0]=='$f'}
            ps=[hmap[n][1] for n in hs if hmap[n][0]=='$e']
            if not 0<len(ps)<=arity:continue
            if target_first:
                pc=[tuple(f for f in fixes if len(f)>=len(p) and set(p).difference(vt)<=fact_tokens[f]) for p in ps]
                ix=tuple(sorted(range(len(ps)),key=lambda i:(len(pc[i]),-len(ps[i]),i)))
                def assigned(k,d,rr):
                    if k==len(ix):
                        if set(d)==set(vt):yield d,tuple(rr[i] for i in range(len(ps)))
                        return
                    i=ix[k]
                    for f in pc[i]:
                        for b in match(ps[i],f,vt,d):
                            yield from assigned(k+1,b,{**rr,i:f})
                for d in match(t,goal,vt,{}):
                    for z,rs in assigned(0,d,{}):
                        if goal in facts:continue
                        try:certificate(name,goal,hs,z,rs)
                        except ProofError:continue
                        return {goal:(name,rs)},False
            else:
                for d,rs in solve_inputs(ps,vt,{},()):
                    for z in fill(vt,d,(t,goal)):
                        if set(z)!=set(vt):continue
                        q=subst(t,z)
                        if q in facts or len(q)>92:continue
                        try:certificate(name,q,hs,z,rs)
                        except ProofError:continue
                        edges.setdefault(q,(name,rs))
    except Budget:capped=True
    return edges,capped
def choose(n,goal,trace,final,active,hmap,ass,vs,dv):
    if final<1:return 'not two final actions',None
    parents={a for a,x in trace[final][2] if a>=0}
    if not parents:return 'no derived essential parent',None
    # Choose final action and latest actually consumed earlier action.
    j=max(parents); p0,p1=trace[j],trace[final]
    if p0[0] not in REG or p1[0] not in REG or not p0[2] or p0[1]==goal:return 'registry or empty hidden premise',None
    deps=set()
    for node in (j,final):
        for i,f in trace[node][2]:
            if node==final and i==j:continue
            if i>=j:return 'boundary visible too late',None
            if len(f)>92:return 'fact length',None
            deps.add(f)
    early={g for _,g,_ in trace[:j] if g[0]=='|-' and len(g)<=92}
    early.update(hmap[h][1] for h in active if hmap[h][0]=='$e')
    if goal in early:return 'direct visible target',None
    if not deps<=early:return 'boundary missing',None
    if len(goal)>92 or len(p0[1])>92:return 'goal length',None
    extras=sorted(early-deps,key=lambda q:H((n,q)))[:5]
    available=frozenset(deps|set(extras))
    typed={(g[0],g[1:]) for _,g,_ in trace[:j] if g[0] in ('wff','setvar','class') and len(g)<=92}
    typed.update((hmap[h][1][0],hmap[h][1][1:]) for h in active if hmap[h][0]=='$f')
    typed=frozenset(typed)
    if len(typed)>260:return 'type pool cap',None
    a,c=action_sets(available,typed,[s for s in REG if s in ass],hmap,ass,vs,dv,goal)
    if goal in a:return 'verified one-action shortcut',None
    if c:return 'first expansion incomplete',None
    if not a:return 'no available typed expansion',None
    def proximity(t):
        a,b=set(t),set(goal)
        return len(a&b)/max(1,len(a|b))
    order=sorted(a,key=lambda s:(len(s),s))[:8]
    greedy=sorted(a,key=lambda s:(-proximity(s),len(s),s))[:8]
    answers={};alternate=False;firstwins={}
    for mode,choices in [('shortest-first',order),('goal-overlap',greedy)]:
        for count,f in enumerate(choices,1):
            b,cap=action_sets(available|{f},typed,[s for s in REG if s in ass],hmap,ass,vs,dv,goal)
            # Prioritize exact goal lookup, not a fixed number of other second suggestions.
            if goal in b:
                firstwins[mode]=count;alternate|=f!=p0[1];break
        answers[mode]=mode in firstwins
    return 'searchable',dict(first_options=len(a),gold_intermediate_exposed=p0[1] in a,
           solves=answers,winner_expansions=firstwins,alternate=alternate,goal=goal,
           prior_count=len(available),types=len(typed))
def audit(p):
    ct=defaultdict(Counter);out=defaultdict(Counter);roots=defaultdict(set);late={}
    def take(label,kind,proof,goal,m,active,hmap,ass,vs,dv):
        residue=int(H(label)[:6],16)%64
        # V293–V295 used SHA-256(raw label) reserves 0/1/2; explicitly exclude them.
        if int(sha256(label.encode()).hexdigest()[:4],16)%64 in (0,1,2) or residue not in (3,4):return
        if ct[kind]['checked roots']>=300:return
        ct[kind]['checked roots']+=1
        tr=[]
        try:r=verify(proof,goal,m,set(active),hmap,ass,vs,dv,trace=tr)
        except ProofError as e:ct[kind]['author replay '+str(e)]+=1;return
        ct[kind]['author replays verified']+=1
        status,x=choose(label,goal,tr,r.get('final trace index',-1),active,hmap,ass,vs,dv)
        ct[kind][status]+=1
        if x:
            key=H(tuple(v if v not in vs else '@' for v in goal))
            late[kind,label]=(residue,key,x)
    source=read(p,inspector=take)
    blocked={(k,h) for (k,n),(g,h,x) in late.items() if g==3}
    for (k,n),(g,h,x) in sorted(late.items()):
        t=k+('/fit' if g==3 else '/hold')
        c=out[t]
        if g==4 and (k,h) in blocked:
            c['held template removed']+=1;continue
        if h in roots[t]:
            c['within-split template removed']+=1;continue
        roots[t].add(h);c['roots']+=1
        c['gold route first step available']+=x['gold_intermediate_exposed']
        c['valid alternate first step']+=x['alternate']
        for z,b in x['solves'].items():
            c[z+' solved']+=b
            c[z+' winning expansions sum']+=x['winner_expansions'].get(z,0)
    return dict(source_sha256=source['source_sha256'],coverage={k:dict(v) for k,v in ct.items()},
           search={k:dict(v) for k,v in out.items()},fit_admitted=False,
           scope='verified two-action replay given supplied earlier source facts, hidden author actions; bounded not complete proof search')
def check():
    f1=('|-','A','->','B');f2=('|-','B','->','C');g=('|-','A','->','C')
    h={'wp':('$f',('wff','p')),'wq':('$f',('wff','q')),'wr':('$f',('wff','r')),
       'ab':('$e',('|-','p','->','q')),'bc':('$e',('|-','q','->','r'))}
    a={'syl':(('|-','p','->','r'),('wp','wq','wr','ab','bc'),())}
    typed={('wff',(q,)) for q in 'ABC'}
    e,cap=action_sets({f1,f2},typed,('syl',),h,a,{'A','B','C'},set(),g)
    assert g in e and not cap
    assert not action_sets({f1,f2},typed-{('wff',('B',))},('syl',),h,a,{'A','B','C'},set(),g)[0]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
