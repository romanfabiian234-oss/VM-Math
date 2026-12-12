"""Stack7: final labels only, arbitrary opaque symbols for elements and operations.
No corpus data, ordinal relation between IDs, or human-language claim.
"""
import random,json,hashlib
from itertools import product
from collections import Counter,defaultdict
from functools import lru_cache
SEEDS=(1543,2473,3517)
N=7
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def pattern(x):
    labels={}
    return tuple(labels.setdefault(k,len(labels))for k in x if k<7)
def structure(x):return tuple(int(i>=7)for i in x)
@lru_cache(None)
def shapes(n):
    if not n:return ((0,),)
    return tuple(a+b+(1,)for k in range(n)for a in shapes(k)for b in shapes(n-k-1))
def split(sh):
    stack=[]
    for c in sh:
        if c:
            b=stack.pop();a=stack.pop();stack.append(a+b+1)
        else:stack.append(0)
    assert len(stack)==1
    return min(a,b),max(a,b)
def family(n,old):
    assert n in (2,3,4)
    return tuple(s for s in shapes(n)if (split(s)[0]==0)==old)
def law(seed):
    randomizer=random.Random(14393*seed+107)
    symbols=list(range(7));randomizer.shuffle(symbols)
    operations=list(range(3));randomizer.shuffle(operations)
    table=tuple(tuple(tuple(symbols.index((a+b,a-b,a*b)[o]%7)for b in symbols)for a in symbols)for o in operations)
    # A translation by a nonzero field element. The pairing certificate
    # uses only the terminal symbols, not this table, shift map or labels.
    c=symbols.index(randomizer.randrange(1,7));shift=operations.index(0)+7
    return table,(c,shift),symbols.index(0),operations
def evaluate(x,table,fifo=False):
    stack=[]
    for token in x:
        if token<7:stack.append(token)
        else:
            if fifo:l=stack.pop(0);r=stack.pop(0)
            else:r=stack.pop();l=stack.pop()
            stack.append(table[token-7][l][r])
    if len(stack)!=1:raise ValueError('bad postfix')
    return stack[0]
def polynomial(x,operations):
    # Coordinates are distinct leaf OCCURRENCES, in left-right order.
    # Expansion is multilinear: disjoint subtrees use disjoint variables.
    # On F7 the reduced polynomial is a complete ordered-variable key.
    stack=[];i=0
    for token in x:
        if token<7:stack.append({1<<i:1});i+=1;continue
        b=stack.pop();a=stack.pop();op=operations[token-7]
        if op==2:
            c={u|v:m*n%7 for u,m in a.items()for v,n in b.items()}
        else:c={**a,**{v:(-n if op else n)%7 for v,n in b.items()}}
        stack.append(c)
    assert len(stack)==1
    return tuple(sorted(stack[0].items()))
def anchors(context):
    for a,b,o in product(range(7),range(7),range(7,10)):
        prefix=(a,b,o)
        yield prefix+context,prefix+context+context
def generate(sh,rng,distinct):
    n=sum(sh);values=list(range(7));ops=list(range(7,10))
    while True:
        if distinct is True:leaves=rng.sample(values,n+1)
        else:
            leaves=[rng.randrange(7)for _ in range(n+1)]
            if distinct is False and len(set(leaves))==len(leaves):continue
        break
    it=iter(leaves)
    return tuple(rng.choice(ops)if c else next(it)for c in sh)
def train(seed):
    table,context,_,_=law(seed)
    rng=random.Random(500*seed+19);buckets={2:[],3:[],4:[]};uniques=set()
    for pair in anchors(context):
        for x in pair:
            buckets[len(x)//2].append(x);uniques.add(x)
    for n,xs in buckets.items():
        counts=Counter(evaluate(x,table)for x in xs)
        while len(xs)<2016:
            x=generate(rng.choice(family(n,True)),rng,False if n>2 else None)
            y=evaluate(x,table)
            if x in uniques or counts[y]>=288:continue
            xs.append(x);uniques.add(x);counts[y]+=1
        assert sorted(counts.values())==[288]*7
    main={n:[(x,evaluate(x,table))for x in xs]for n,xs in buckets.items()}
    # One-for-one alternative with the same length, skeleton, target class
    # and row order. The actual leaf-equality pattern need not be identical.
    alt={n:list(rows)for n,rows in main.items()}
    for n in (2,3):
        for j,(old,y)in enumerate(main[n][:147]):
            while True:
                new=generate(structure(old),rng,False if n==3 else None)
                if new not in uniques and evaluate(new,table)==y:break
            alt[n][j]=(new,y);uniques.add(new)
    # Reindex both so no natural minibatch is an ordered anchor list.
    for n in main:
        inds=list(range(len(main[n])));rng.shuffle(inds)
        main[n]=[main[n][j]for j in inds];alt[n]=[alt[n][j]for j in inds]
        assert all(structure(x)==structure(y) and u==v for (x,u),(y,v)in zip(main[n],alt[n],strict=True))
    return main,alt
def panels(seed,paired,alt):
    table,context,zero,ops=law(seed)
    rng=random.Random(seed*512+307)
    src=[x for m in (paired,alt)for rows in m.values()for x,_ in rows]
    old_shapes=set(map(structure,src))
    old_patterns=set(map(pattern,src))
    old_keys={polynomial(x,ops)for x in src}
    seen=set(src);panels={};stats={}
    def sample(name,bases,mode,k,shape_fresh,pattern_fresh):
        samples=[];hist=Counter()
        for sh in bases:
            assert (sh not in old_shapes)==shape_fresh
            n=sum(sh);count=Counter()
            while sum(count.values())<7*k:
                x=generate(sh,rng,mode)
                if x in seen or (pattern(x)not in old_patterns)!=pattern_fresh:continue
                y=evaluate(x,table)
                if count[y]>=k:continue
                count[y]+=1;seen.add(x)
                novel=n>4 or polynomial(x,ops)not in old_keys
                mixed=len({z for z in x if z>=7})>1
                shift=evaluate(x,table,True)!=y
                samples.append((x,y,novel,mixed,shift))
                hist.update(total=1,unseen_poly=novel,mixed=mixed,fifo_change=shift,nonzero=y!=zero)
            assert sorted(count.values())==[k]*7
        rng.shuffle(samples)
        panels[name]=samples;stats[name]=dict(hist,shapes=len(bases))
    for n in (3,4):
        fresh=family(n,False);known=family(n,True)
        k=112//len(fresh)
        sample('joint'+str(n),fresh,True,k,True,True)
        sample('shape'+str(n),fresh,False,k,True,False)
        sample('leaf'+str(n),known,True,14,False,True)
    for n in (6,10):
        sample('deep'+str(n),tuple(rng.sample(shapes(n),28)),None,4,True,True)
    return panels,stats

def recover(paired,context):
    # A strong deterministic comparator: recover an unknown transition
    # from repeated RIGHT-CONTEXT interventions on the same prefix.
    labels={x:y for rows in paired.values()for x,y in rows}
    translation={}
    data=[]
    for x,xx in anchors(context):
        one,two=labels[x],labels[xx]
        if translation.setdefault(one,two)!=two:raise ValueError('inconsistent context')
        data.append((x[:3],one))
    if len(translation)!=7 or len(set(translation.values()))!=7:raise ValueError('context not bijective')
    inv={b:a for a,b in translation.items()}
    return {p:inv[y]for p,y in data}
