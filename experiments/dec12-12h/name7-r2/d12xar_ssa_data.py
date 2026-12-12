"""Name7: typed, immutable register snapshots; no corpus, natural-language or raw ID embedding.
A word is (initial tuple of (name, value), nonempty tuple of (new_name, opcode, argument_names)).
Every write is fresh. All three arguments must be distinct existing bindings. Earlier argument
order (not definition order) determines operand order once a pair is selected.
"""
import random
from collections import Counter
from itertools import product
import d12xar_stack_data as S
SEEDS=(7621,8837,9949)
ARMS=('binding','absolute','cue','lookup','role','granted')
PAIRS=((0,1),(0,2),(1,2))
BASES=(1,1000001,2000001)
NTRAIN=5376

def law(seed):
    rng=random.Random(seed*16661+631)
    carrier=list(range(7));rng.shuffle(carrier)
    meanings=list(product(range(3),range(3)));rng.shuffle(meanings)
    table=tuple(tuple(tuple(carrier.index((a+b,a-b,a*b)[op]%7)for b in carrier)for a in carrier)for op,r in meanings)
    roles=tuple(r for op,r in meanings)
    context=7+meanings.index((0,0)),carrier.index(rng.randrange(1,7))
    return table,roles,context,carrier.index(0)

def validate(word):
    def tup(x,n):
        if type(x)is not tuple or len(x)!=n:raise ValueError('tuple arity')
    def name(x):
        if type(x)is not int or not 1<=x<2**31:raise ValueError('name')
    tup(word,2);init,steps=word
    if type(init)is not tuple or type(steps)is not tuple or not steps:raise ValueError('word')
    live=set()
    for p in init:
        tup(p,2);k,v=p;name(k)
        if k in live:raise ValueError('duplicate definition')
        if type(v)is not int or not 0<=v<7:raise ValueError('value')
        live.add(k)
    for p in steps:
        tup(p,3);new,a,q=p;name(new)
        if new in live:raise ValueError('duplicate definition')
        if type(a)is not int or not 7<=a<16:raise ValueError('opcode')
        tup(q,3)
        for k in q:
            name(k)
            if k not in live:raise ValueError('unknown binding')
        if len(set(q))!=3:raise ValueError('request not distinct')
        live.add(new)
    return word

def evaluate(word,table,roles):
    init,steps=validate(word);live=dict(init)
    for dst,op,q in steps:
        a,b=PAIRS[roles[op-7]]
        live[dst]=table[op-7][live[q[a]]][live[q[b]]]
    return live[dst]

def names(word):
    return tuple(a for a,b in word[0])+tuple(a for a,b,c in word[1])

def relabel(word,ids):
    ids=dict(zip(names(word),ids,strict=True))
    return (tuple((ids[a],v)for a,v in word[0]),
            tuple((ids[a],o,tuple(ids[k]for k in q))for a,o,q in word[1]))

def canonical(word):return relabel(word,range(1,sum(map(len,word))+1))

def anchors():
    for a,b,c,k in product(range(7),range(7),range(7),range(7,16)):
        yield (a,b,c,k)

def induce(data,context):
    """Privileged identification from TRAIN contexts. Recover essential inputs
    by variation and then the table. No primitive or routing supervision.
    """
    groups={};sigma={};wanted={key for key in anchors()}
    op,u=context
    for n in (2,3):
        for word,y in data[n][:9*343]:
            init,steps=word;states=dict(init)
            key=tuple(states[q]for q in steps[0][2])+(steps[0][1],)
            if key not in wanted:raise ValueError('coverage')
            for j,(dest,action,q)in enumerate(steps[1:],1):
                assert action==op and q[0]==steps[j-1][0] and states[q[1]]==states[q[2]]==u
            if n in groups.setdefault(key,{}):raise ValueError('duplicate')
            groups[key][n]=y
    if groups.keys()!=wanted:raise ValueError('anchor count')
    for pair in groups.values():
        if sigma.setdefault(pair[2],pair[3])!=pair[3]:raise ValueError('inconsistent context')
    if len(sigma)!=7 or len(set(sigma.values()))!=7:raise ValueError('translation')
    inverse={y:x for x,y in sigma.items()}
    table=[];roles=[]
    for k in range(7,16):
        keys={r[:3]:inverse[v[2]]for r,v in groups.items()if r[-1]==k}
        fits=[]
        for j,(a,b)in enumerate(PAIRS):
            chart={}
            if all(chart.setdefault((p[a],p[b]),y)==y for p,y in keys.items()):
                assert len(chart)==49
                fits.append((j,tuple(tuple(chart[x,y]for y in range(7))for x in range(7))))
        if len(fits)!=1:raise ValueError('not identified')
        role,op=fits[0];roles.append(role);table.append(op)
    return tuple(table),tuple(roles)

def ids(rng,n,base):return rng.sample(range(base,base+800000),n)

def _anchor_words(rng,key,context):
    a,b,c,k=key;op,u=context
    for n in (2,3):
        keys=ids(rng,2*n+3,BASES[0]);ref=keys[:5]
        v=[a,b,c,u,u]+[u]*(n-2)
        init=list(zip(keys,v));rng.shuffle(init)
        dst=keys[n+3:];steps=[(dst[0],k,tuple(ref[:3]))]
        steps+=[(dst[j],op,(dst[j-1],(ref[3]if j==1 else keys[5]),ref[4]))for j in range(1,n)]
        yield tuple(init),tuple(steps)

def _word(rng,sh,roles,base,distinct=False,repeat=False,contrast=None,dag=False):
    n=sum(sh);m=n+3
    keys=ids(rng,m+n,base)
    while True:
        vs=rng.sample(range(7),m)if distinct else [rng.randrange(7)for _ in range(m)]
        if not repeat or len(set(vs[:n+1]))<n+1:break
    # n+1 expression leaves, plus two spare bindings.
    entries=list(zip(keys[:m],vs,strict=True));rng.shuffle(entries)
    stack=[];steps=[];i=0;ban=set();pair=None
    for bit in sh:
        if not bit:
            stack.append(keys[i]);i+=1;continue
        t=len(steps);b=stack.pop();a=stack.pop();op=rng.randrange(7,16)
        if dag and t==n-1:
            # Reuse a proper descendant of the left child at the root;
            # no previous instruction is dropped in the left-comb case.
            assert sh==((0,0,1)+(0,1)*(n-1))
            b=steps[0][0]
        if contrast is not None and t==0:
            op,side,equal=contrast;extra=keys[m-1]
            selected=(a,b)[side]
            pair=selected,extra;ban.update(pair)
            if equal:
                entries=[(q,dict(entries)[selected]if q==extra else value)for q,value in entries]
        else:
            extra=rng.choice([v for v in keys[:m+t]if v not in ban and v not in (a,b)])
        h,j=PAIRS[roles[op-7]];q=[extra]*3;q[h]=a;q[j]=b
        dst=keys[m+t];steps.append((dst,op,tuple(q)));stack.append(dst)
    word=(tuple(entries),tuple(steps))
    if pair is None:return word
    left,right=pair
    init=tuple((right if k==left else left if k==right else k,v)for k,v in entries)
    return word,(init,word[1])

def train(seed):
    rng=random.Random(3571*seed+194)
    table,roles,ctx,_=law(seed);out={2:[],3:[],4:[]};seen=set()
    for key in anchors():
        for n,word in enumerate(_anchor_words(rng,key,ctx),2):
            sig=canonical(word);assert sig not in seen
            seen.add(sig);out[n].append((word,evaluate(word,table,roles)))
    for n,v in out.items():
        hist=Counter(y for x,y in v)
        assert max(hist.values(),default=0)<NTRAIN//7
        shapes=S.family(n,True)
        while len(v)<NTRAIN:
            word=_word(rng,rng.choice(shapes),roles,BASES[0],repeat=n>2)
            y=evaluate(word,table,roles);sig=canonical(word)
            if hist[y]>=NTRAIN//7 or sig in seen:continue
            hist[y]+=1;seen.add(sig);v.append((word,y))
        assert sorted(hist.values())==[NTRAIN//7]*7
    return out

def topology(word,roles):
    """Semantic selected dependency graph in instruction coordinates, plus ordered leaf-value pattern.
    Metadata for the split proof only. Never provided to learners."""
    init,steps=word
    node={k:0 for k,v in init};used=Counter();leafseq=[]
    edges=[]
    for t,(k,o,q)in enumerate(steps,1):
        a,b=(q[j]for j in PAIRS[roles[o-7]])
        edges.append((node[a],node[b]));node[k]=t;used.update((a,b))
        for src in (a,b):
            if not node[src]:leafseq.append(dict(init)[src])
    return tuple(edges),S.pattern(leafseq),max(used.values())

def panels(seed,data):
    rng=random.Random(2143*seed+769)
    table,roles,ctx,zero=law(seed);out={}
    seen={canonical(x)for v in data.values()for x,_ in v}
    def add(group,x,y):
        key=canonical(x);assert key not in seen;seen.add(key)
        out.setdefault(group,[]).append((x,y))
    for n,cnt in [(3,1),(4,4),(6,16),(10,28)]:
        shapes=S.family(n,False)if n<5 else rng.sample(S.shapes(n),cnt)
        assert len(shapes)==cnt
        group=('joint'if n<5 else'deep')+str(n)
        for sh in shapes:
            hist=Counter();quota=112//cnt
            while sum(hist.values())<7*quota:
                word=_word(rng,sh,roles,BASES[1],distinct=n<5)
                v=evaluate(word,table,roles)
                if hist[v]<quota and canonical(word)not in seen:
                    hist[v]+=1;add(group,word,v)
        rng.shuffle(out[group])
    for group,equal in [('effect6',False),('neutral6',True)]:
        for op,side,trial in product(range(7,16),range(2),range(28)):
            while True:
                x,z=_word(rng,rng.choice(S.shapes(6)),roles,BASES[1],contrast=(op,side,equal))
                y=evaluate(x,table,roles);w=evaluate(z,table,roles)
                if (y==w)!=equal or canonical(x)in seen or canonical(z)in seen:continue
                add(group,x,y);add(group,z,w);break
    out['rename6']=[(relabel(x,ids(rng,sum(map(len,x)),BASES[2])),y)for x,y in out['effect6']]
    for j in range(504):
        x=_word(rng,(0,0,1)+(0,1)*7,roles,BASES[1],dag=True)
        add('reuse8',x,evaluate(x,table,roles))
    return out
