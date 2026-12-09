"""Standalone inert interpreter for the bounded Metamath proof-replay audit."""
import argparse,re
from collections import Counter,defaultdict
from hashlib import sha1,sha256
from itertools import combinations
from pathlib import Path
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
PIN='3ae70275ae840a49dabcc766c25ec2bd3c0f885c'
SIZE=52307627
LIMIT=2000
class ProofError(ValueError):pass
def tok(p):
    with p.open(encoding='utf-8') as f:
        for line in f:yield from line.split()
def clean(seq):
    it=iter(seq)
    for t in it:
        if t=='$(':
            for q in it:
                if q=='$)':break
            else:raise ProofError('comment not closed')
        elif t in ('$[','$]','$)'):raise ProofError('unadmitted syntax')
        else:yield t
def ended(it,end):
    out=[]
    for t in it:
        if t==end:return tuple(out)
        out.append(t)
        if len(out)>90000:raise ProofError('statement budget')
    raise ProofError('unexpected EOF')
def compression(proof,m):
    if not proof:return
    if proof[0]!='(':
        yield from proof;return
    if ')' not in proof:raise ProofError('compressed header')
    i=proof.index(')');keys=(*m,*proof[1:i]);total=0
    for block in proof[i+1:]:
        for c in block:
            if 'A'<=c<='T':
                j=total*20+ord(c)-64;total=0
                yield keys[j-1] if j<=len(keys) else j-len(keys)-1
            elif 'U'<=c<='Y':
                total=total*5+ord(c)-84
                if total>1000000:raise ProofError('encoded index budget')
            elif c=='Z' and total==0:yield None
            elif c=='?':raise ProofError('incomplete proof')
            else:raise ProofError('compressed character')
    if total:raise ProofError('incomplete encoded index')
def subst(s,d):
    return tuple(q for x in s for q in d.get(x,(x,)))
def pair(x,y):
    return (x,y) if x<y else (y,x)
def verify(proof,target,m,active,hmap,ass,variables,dv,*,watch=None,swap=None,trace=None,typed_flow=None):
    stack=[];saved=[];report=Counter();parents=[];remember=[]
    for label in compression(proof,m):
        report['operations']+=1
        if report['operations']>LIMIT:raise ProofError('budget')
        if label is None:
            if not stack:raise ProofError('save empty')
            saved.append(stack[-1]);report['saved']+=1
            if trace is not None:remember.append(parents[-1])
        elif isinstance(label,int):
            if label>=len(saved):raise ProofError('unbound saved ref')
            stack.append(saved[label]);report['recall']+=1
            if trace is not None:parents.append(remember[label])
        elif label in active:
            stack.append(hmap[label][1]);report['hyp']+=1
            if trace is not None:parents.append(-1)
        elif label in ass:
            t,labels,dvs=ass[label];n=len(labels)
            if n>len(stack):raise ProofError('stack underflow')
            args=stack[-n:] if n else []
            if trace is not None:
                ps=parents[-n:] if n else []
                if n:del parents[-n:]
            if n:del stack[-n:]
            d={}
            for arg,hl in zip(args,labels):
                kind,h=hmap[hl]
                if kind!='$f':continue
                if not arg or arg[0]!=h[0]:raise ProofError('type mismatch')
                d[h[1]]=arg[1:]
            if swap and swap[0]==report['operations']:
                _,i,j=swap
                assert hmap[labels[i]][0]==hmap[labels[j]][0]=='$e'
                args[i],args[j]=args[j],args[i]
            for arg,hl in zip(args,labels):
                kind,h=hmap[hl]
                if kind=='$e' and subst(h,d)!=arg:raise ProofError('essential mismatch')
            if watch is not None and not watch:
                ix=[i for i,x in enumerate(labels) if hmap[x][0]=='$e']
                for i,j in combinations(ix,2):
                    a,b=args[i],args[j]
                    if a[0]==b[0] and a!=b and len(a)==len(b):
                        watch.append((report['operations'],i,j,Counter(a)==Counter(b)))
                        break
            for a,b in dvs:
                for x in set(d[a])&variables:
                    for y in set(d[b])&variables:
                        if x==y or pair(x,y) not in dv:raise ProofError('disjoint mismatch')
                        report['disjoint']+=1
            stack.append(subst(t,d))
            if trace is not None:
                es=tuple((ps[i],args[i]) for i,h in enumerate(labels) if hmap[h][0]=='$e')
                trace.append((label,stack[-1],es));parents.append(len(trace)-1)
                if typed_flow is not None:
                    typed_flow.append(tuple((hmap[h][0],hmap[h][1],a) for h,a in zip(labels,args)))
            if len(stack[-1])>16000:raise ProofError('expression budget')
            report['apply']+=1
            report['essentials']+=sum(hmap[x][0]=='$e' for x in labels)
        else:raise ProofError('inactive or forward reference')
        report['max stack']=max(report['max stack'],len(stack))
    if stack!=[target]:raise ProofError('terminal mismatch')
    if trace is not None:
        if len(parents)!=1:raise ProofError('trace stack divergence')
        tail=parents[0]
        if tail>=0:
            report['final trace index']=tail
            depth=[]
            for i,(rule,expr,es) in enumerate(trace):
                assert all(j<i and (j<0 or trace[j][1]==a) for j,a in es)
                depth.append(1+max((depth[j] for j,a in es if j>=0 and a!=expr),default=0))
            visits={tail}; todo=[tail]
            while todo:
                for j,a in trace[todo.pop()][2]:
                    if j>=0 and j not in visits:visits.add(j);todo.append(j)
            report['essential depth without repeated edge expression']=depth[tail]
            report['ancestor actions']=len(visits)
            report['distinct ancestor rule labels']=len({trace[j][0] for j in visits})
            report['target repeated as direct premise']=any(a==target for _,a in trace[tail][2])
    return report
def family(s,known):
    if s[0]=='|-' and set(s)&{'+','+e','x.','/','NN','ZZ','RR','^'}:return 'arithmetic-token'
    if s[0]=='|-' and set(s)<={'|-','(',')','->','<->','/\\','\\/','-.','T.','F.'}|known:return 'propositional-token'
    return 'other'
def read(p,*,intervene=False,flow=False,inspector=None):
    if p.stat().st_size!=SIZE:raise ValueError('author size check')
    h=sha1(usedforsecurity=False);h.update(('blob '+str(SIZE)+'\0').encode())
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=PIN:raise ValueError('author Git blob')
    src=iter(clean(tok(p)));vs=set();scope=[([],set())]
    ass={};hmap={};known=set();ct=Counter();counts=defaultdict(Counter);seals=defaultdict(list);tops={}
    for k in src:
        if k=='$'+'{':
            scope.append(([],set()));continue
        if k=='$}':
            if len(scope)<=1:raise ProofError('scope close')
            scope.pop();continue
        if k in ('$c','$v','$d'):
            ls=ended(src,'$.')
            if k=='$v':vs.update(ls)
            if k=='$d':scope[-1][1].update(pair(x,y) for x,y in combinations(ls,2))
            continue
        label=k;k=next(src)
        if k not in ('$e','$f','$p','$a') or label in ass or label in hmap:raise ProofError('invalid labelled statement')
        if k=='$p':
            goal=ended(src,'$=');proof=ended(src,'$.')
        else:goal=ended(src,'$.');proof=None
        if k in ('$e','$f'):
            if k=='$f' and len(goal)!=2:raise ProofError('floating statement')
            hmap[label]=(k,goal);scope[-1][0].append(label)
            if k=='$f' and goal[0]=='wff':known.add(goal[1])
            continue
        active=tuple(x for a,_ in scope for x in a)
        essential=[hmap[x][1] for x in active if hmap[x][0]=='$e']
        mand=(set(goal)|{x for a in essential for x in a})&vs
        dv=set().union(*(d for _,d in scope))
        m=tuple(x for x in active if hmap[x][0]=='$e' or hmap[x][1][1] in mand)
        ds=tuple(sorted((a,b) for a,b in dv if a in mand and b in mand))
        if proof is not None:
            kind=family(goal,known);d=counts[kind];d['theorems']+=1
            if inspector is not None:
                inspector(label,kind,proof,goal,m,active,hmap,ass,vs,dv)
            if inspector is None and d['attempted']<(90 if intervene or flow else 64) and int(sha256(label.encode()).hexdigest()[:4],16)%64==(2 if flow else int(intervene)):
                d['attempted']+=1
                watch=[]
                try:r=verify(proof,goal,m,set(active),hmap,ass,vs,dv,watch=watch if intervene else None,trace=[] if flow else None)
                except ProofError as e:d['reject '+str(e)]+=1
                else:
                    d['verified']+=1;d['recalled_subproof']+=bool(r['recall'])
                    d['exercised_disjoint']+=bool(r['disjoint']);d['multiple_essential_checks']+=r['essentials']>=2
                    seals[kind].append((label,sha256(repr(goal).encode()).hexdigest()))
                    if flow:
                        z=r['essential depth without repeated edge expression']
                        d['essential path at least two actions']+=int(z>=2)
                        d['essential path at least three actions']+=int(z>=3)
                        d['direct target-as-premise shortcut']+=int(r['target repeated as direct premise'])
                        d['3+ actual ancestor actions']+=int(r['ancestor actions']>=3)
                    if intervene and watch:
                        step,i,j,strict=watch[0]
                        d['nontrivial matched swap']+=1;d['equal-token-bag swap']+=int(strict)
                        try:verify(proof,goal,m,set(active),hmap,ass,vs,dv,swap=(step,i,j))
                        except ProofError as e:d['mutant rejected: '+str(e)]+=1
                        else:d['mutant accepted']+=1
                    u=tops.setdefault(kind,Counter())
                    for z,v in r.items():u[z]=max(u[z],v)
        else:ct['axiom_or_syntax']+=1
        ass[label]=(goal,m,ds);ct['all_assertions']+=1;ct['theorems']+=proof is not None
    if len(scope)!=1:raise ProofError('unbalanced final scope')
    return dict(totals=dict(ct),coverage={k:dict(v) for k,v in counts.items()},maxima={k:dict(v) for k,v in tops.items()},
       verified_seals={k:sha256(repr(sorted(v)).encode()).hexdigest() for k,v in seals.items()},author_git_blob=PIN,source_sha256=digest(p),
       fit_admitted=False,intervention=intervene,flow=flow,scope='bounded individual compressed author proof replay over preceding declarations; no full database claim')
def check():
    assert list(compression(('(','h',')','ABZC'),('wa',)))==['wa','h',None,0]
    assert list(compression(('(',*[str(i) for i in range(45)],')','UA'),()))==['20']
    h={'wa':('$f',('wff','a')),'wb':('$f',('wff','b')),'ha':('$e',('|-','a')),'hx':('$e',('|-','x')),
       'wx':('$f',('wff','x')),'wy':('$f',('wff','y'))}
    s={'lift':(('|-','b'),('wa','wb','ha'),(('a','b'),))}
    a=('wx','wy','hx','lift')
    assert verify(a,('|-','y'),(),{'wx','wy','hx'},h,s,{'a','b','x','y'},{('x','y')})['disjoint']==1
    for p,d in ((a,set()),(('wx','wx','hx','lift'),{('x','y')}),(('wy','wx','hx','lift'),{('x','y')})):
        try:verify(p,('|-','y'),(),{'wx','wy','hx'},h,s,{'a','b','x','y'},d)
        except ProofError:pass
        else:raise AssertionError('invalid substitute')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--intervene',action='store_true');p.add_argument('--flow',action='store_true');p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,read(a.source,intervene=a.intervene,flow=a.flow))
