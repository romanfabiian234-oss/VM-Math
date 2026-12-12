"""Unknown-route Stack7: six opaque instructions with hidden arithmetic and wiring.
Only the shared seven leaf/output IDs and push vs reduce arity are supplied.
A reduction selects two live cells i<j (older operand first), deletes those
positions, preserves survivors in order, and appends the result.
"""
from itertools import product
from collections import Counter
import random
import d12xar_stack_data as S
SEEDS=(4621,5723,6827)
ARMS=('relative','lifo','fifo','shared','binary','granted','transformer32')
def law(seed):
    r=random.Random(7919*seed+391)
    data=list(range(7));r.shuffle(data)
    meanings=list(product(range(3),('L','F')));r.shuffle(meanings)
    table=tuple(tuple(tuple(data.index((a+b,a-b,a*b)[o]%7)for b in data)for a in data)for o,_ in meanings)
    routes=tuple(b for _,b in meanings)
    ctx=(data.index(r.randrange(1,7)),7+meanings.index((0,'L')))
    twin={j+7:7+next(k for k,d in enumerate(meanings)if d[0]==v[0]and k!=j)for j,v in enumerate(meanings)}
    return table,routes,ctx,twin,data.index(0),tuple(o for o,b in meanings)
def widths(x):
    n=0;out=[]
    for a in x:
        if a<7:n+=1
        else:
            if n<2:raise ValueError('underflow')
            out.append(n);n-=1
    if n!=1:raise ValueError('unreduced')
    return tuple(out)
def evaluate(x,table,routes):
    s=[]
    for a in x:
        if a<7:s.append(a);continue
        route=routes[a-7]
        if route=='L':l,r=s[-2:];del s[-2:]
        elif route=='F':l,r=s[:2];del s[:2]
        elif route=='X':l,r=s[0],s[-1];s=s[1:-1]
        else:raise ValueError('route')
        s.append(table[a-7][l][r])
    assert len(s)==1
    return s[0]
def contexts(c):
    for prefix in product(range(7),range(7),range(7,13)):
        yield prefix+c,prefix+c+c
def sample(sh,rng,mode=None):
    n=sum(sh)
    while True:
        vs=rng.sample(range(7),n+1)if mode=='distinct'else [rng.randrange(7)for _ in range(n+1)]
        if mode!='repeat'or len(set(vs))<n+1:break
    vs=iter(vs)
    return tuple(rng.randrange(7,13)if w else next(vs)for w in sh)
def train(seed):
    table,routes,ctx,*_=law(seed)
    rng=random.Random(seed*19+163);rows={2:[],3:[],4:[]};seen=set()
    for x,y in contexts(ctx):
        rows[2].append(x);rows[3].append(y);seen.update((x,y))
    result={}
    for n,items in rows.items():
        count=Counter(evaluate(x,table,routes)for x in items)
        while len(items)<3360:
            x=sample(rng.choice(S.family(n,True)),rng,'repeat'if n!=2 else None)
            y=evaluate(x,table,routes)
            if x in seen or count[y]>=480:continue
            items.append(x);seen.add(x);count[y]+=1
        assert sorted(count.values())==[480]*7
        rng.shuffle(items)
        result[n]=[(x,evaluate(x,table,routes))for x in items]
    return result

def induce(data,ctx):
    # Granted pairing and endpoint-or-extreme route family. No operation
    # table, endpoint role, internal output or intervention result as input.
    labels={x:y for rows in data.values()for x,y in rows}
    perm={};items=[]
    for x,y in contexts(ctx):
        a,b=labels[x],labels[y]
        if perm.setdefault(a,b)!=b:raise ValueError('inconsistent terminal pairs')
        items.append((x[:3],a))
    if len(perm)!=7 or len(set(perm.values()))!=7:raise ValueError('not a bijection')
    rev={v:k for k,v in perm.items()};op={p:rev[v]for p,v in items}
    table=tuple(tuple(tuple(op[i,j,a]for j in range(7))for i in range(7))for a in range(7,13))
    evidence=[];route=[]
    for a in range(7,13):
        # a,b,c,action,other has widths 3,2; only action is informative.
        probes=[(x,y)for x,y in data[2]if x[2]<7 and x[3]==a]
        errors={v:sum(evaluate(x,table,(v,)*6)!=y for x,y in probes)for v in 'LFX'}
        found=[v for v,h in errors.items()if h==0]
        if len(found)!=1:raise ValueError('not identified')
        route.append(found[0]);evidence.append(dict(n=len(probes),errors=errors))
    return table,tuple(route),evidence

def panels(seed,train):
    table,routes,ctx,twin,zero,ops=law(seed)
    rng=random.Random(seed*2077+977);seen={x for rows in train.values()for x,y in rows}
    oldsh=set(map(S.structure,seen));oldpt=set(map(S.pattern,seen))
    bases={}
    for n in (3,4):bases[n]=S.family(n,False)
    for n,k in ((6,7),(10,28)):
        eligible=[sh for sh in S.shapes(n)if max(widths(tuple(7 if b else 0 for b in sh)))>5]
        bases[n]=tuple(rng.sample(eligible,k))
    sets={};stats={}
    def describe(x):
        y=evaluate(x,table,routes)
        l=evaluate(x,table,('L',)*6)
        f=evaluate(x,table,('F',)*6)
        return x,y,l,f,max(widths(x))
    for n in (3,4,6,10):
        group='joint'+str(n)if n<6 else'deep'+str(n)
        examples=[];quota=112//len(bases[n])
        assert quota*len(bases[n])==112
        for sh in bases[n]:
            h=Counter()
            while sum(h.values())<7*quota:
                x=sample(sh,rng,'distinct'if n in (3,4)else None)
                y=evaluate(x,table,routes)
                if x in seen or h[y]>=quota:continue
                h[y]+=1;seen.add(x);examples.append(describe(x))
        rng.shuffle(examples);sets[group]=examples
    for name,n,each in [('switch6',6,168),('switch10',10,168),('neutral3',3,72)]:
        examples=[]
        for kind in range(3):
            for k in range(each):
                while True:
                    x=sample(rng.choice(bases[n]),rng,'distinct'if n==3 else None)
                    spots=[j for j,t in enumerate(x)if t>=7]
                    if n==3:i=spots[-1]
                    else:i=spots[widths(x).index(max(widths(x)))]
                    a=next(j+7 for j,op in enumerate(ops)if op==kind and routes[j]==('L'if k%2==0 else 'F'))
                    x=x[:i]+(a,)+x[i+1:]
                    y=x[:i]+(twin[a],)+x[i+1:]
                    if x in seen or y in seen:continue
                    u,v=describe(x),describe(y)
                    if n==3:assert u[1]==v[1]
                    elif u[1]==v[1]:continue
                    assert u[2:]==v[2:]
                    seen.update((x,y));examples.extend((u,v));break
        sets[name]=examples
    for name,examples in sets.items():
        assert all(S.structure(x)not in oldsh and S.pattern(x)not in oldpt for x,*_ in examples)
        stats[name]=dict(n=len(examples),both_sensitive=sum(y!=l and y!=f for x,y,l,f,w in examples),
           differs_lifo=sum(y!=l for x,y,l,f,w in examples),differs_fifo=sum(y!=f for x,y,l,f,w in examples),
           max_width=max(u[-1]for u in examples),unseen_width=sum(w>5 for x,y,l,f,w in examples),nonzero=sum(y!=zero for x,y,*_ in examples))
    return sets,stats
