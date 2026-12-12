"""Branch7: synthetic comparison of two interpreted Stack7 expressions.
Secret total order is sampled independently of arithmetic; rank reversal
paired with flipping all predicate orientations is observationally equivalent.
"""
from itertools import permutations,combinations,product
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import random
import d12xar_stack_data as S
SEEDS=S.SEEDS
ALL=tuple(combinations(range(7),2))
BASE=frozenset(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(3,4),(3,6),(4,5),(5,6)))
OPS=((1,False),(1,True),(-1,False),(-1,True))
def compatible(edges):
    out=[]
    for path in permutations(range(7)):
        if any(tuple(sorted(edge))not in edges for edge in zip(path,path[1:])):continue
        rank=tuple(path.index(a)for a in range(7))
        if {3,4,5,6}<={abs(rank[a]-rank[b])for a,b in ALL if(a,b)not in edges}:out.append(rank)
    return tuple(out)

def public(seed):
    labels=random.Random(159733*seed+843).sample(range(7),7)
    return frozenset(tuple(sorted((labels[a],labels[b])))for a,b in BASE)

@lru_cache(None)
def secret(seed):
    choices=compatible(public(seed));rng=random.Random(200713*seed+65537)
    rank=rng.choice(choices)
    order=list(OPS);rng.shuffle(order)
    return rank,tuple(order)

def predicate(secret,a,b,token):
    rank,ops=secret
    direction,tie=ops[token]
    return tie if a==b else direction*(rank[b]-rank[a])>0

def outcomes(rng,repeats):
    # Balanced payloads independent of branch. Both columns are permutations
    # on each pass; neither ordering of the comparison is privileged.
    for _ in range(repeats):
        d=rng.randrange(1,7)
        for a in rng.sample(range(7),7):yield a,(a+d)%7

def expressions(rng,table,n,a,b,coupled):
    """Generate two nontrivial words with exact requested outputs.
    On coupled panels keep the arity word, all opcodes and first leaf
    identical across the two operands. Never condition on predicate truth.
    """
    def draw(sh,ops,initial,out,omit=None):
        for _ in range(72):
            op=iter(ops)
            x=(initial,)+tuple(next(op)if t else rng.randrange(7)for t in sh[1:])
            if x!=omit and S.evaluate(x,table)==out:return x
    while True:
        sh=rng.choice(S.shapes(n));o=rng.choices(range(7,10),k=n);z=rng.randrange(7)
        x=draw(sh,o,z,a)
        if x is None:continue
        if not coupled:sh=rng.choice(S.shapes(n));o=rng.choices(range(7,10),k=n);z=rng.randrange(7)
        y=draw(sh,o,z,b,x)
        if y is not None:return x,y

def training(seed):
    # Generate ALL raw inputs without accessing the secret order or predicate.
    edges=public(seed);table=S.law(seed)[0];rng=random.Random(seed*1307+617);prompts=[]
    cells=[(a,b)for a,b in product(range(7),repeat=2)if a==b or tuple(sorted((a,b)))in edges]
    for (a,b),k in product(cells,range(4)):
        for yes,no in outcomes(rng,2):
            left,right=expressions(rng,table,2,a,b,False)
            prompts.append((k,left,right,yes,no))
    rng.shuffle(prompts)
    return prompts

def label(seed,prompt):
    k,x,y,yes,no=prompt;table=S.law(seed)[0]
    a,b=S.evaluate(x,table),S.evaluate(y,table)
    return yes if predicate(secret(seed),a,b,k)else no

def panels(seed):
    table=S.law(seed)[0];edges=public(seed);held=[p for p in ALL if p not in edges]
    rank,ops=secret(seed);rng=random.Random(seed*2579+7907);result={}
    def pair(target,p,q):
        target.extend((p,q))
    for name,n,subset in [('novel3',3,held),('novel6',6,held),('familiar3',3,sorted(edges))]:
        examples=[]
        for (a,b),o in product(subset,range(4)):
            for yes,no in outcomes(rng,2):
                x,y=expressions(rng,table,n,a,b,True)
                pair(examples,(o,x,y,yes,no),(o,y,x,yes,no))
        result[name]=examples
    for name in ('mirror6','noop6','equal3'):
        examples=[]
        cells=[(a,b)for pair0 in held for a,b in (pair0,pair0[::-1])]if name!='equal3'else [(a,a)for a in range(7)]
        for (a,b),key in product(cells,range(2)):
            if name=='mirror6':alternatives=((1,bool(key)),(-1,bool(key)))
            else:alternatives=((1-2*key,False),(1-2*key,True))
            i,j=(ops.index(law)for law in alternatives)
            for yes,no in outcomes(rng,2):
                x,y=expressions(rng,table,3 if name=='equal3'else 6,a,b,True)
                pair(examples,(i,x,y,yes,no),(j,x,y,yes,no))
        result[name]=examples
    result['direct']=[(o,(a,),(b,),1,0)for o,a,b in product(range(4),range(7),range(7))]
    return result

def induce(train,execute):
    # Use visible terminal symbols only; no secret ordering or rule lookup.
    seen={};out={}
    for (k,x,y,t,f),z in train:
        if z not in (t,f)or t==f:raise ValueError('ambiguous outcome')
        cell=(k,execute(x),execute(y))
        if seen.setdefault(cell,z==t)!=(z==t):raise ValueError('inconsistent label')
    for k in range(4):
        relation={(a,b)if v else(b,a)for(j,a,b),v in seen.items()if k==j and a!=b}
        while True:
            add={(a,b)for a,m in relation for m1,b in relation if m==m1}
            if add<=relation:break
            relation|=add
        if len(relation)!=21 or any(a==b or(b,a)in relation for a,b in relation):
            raise ValueError('not identified')
        for a,b in product(range(7),repeat=2):
            out[k,a,b]=seen[k,a,a] if a==b else (a,b)in relation
    return seen,out

def controls(seen):
    wins=Counter();visits=Counter()
    for(k,a,b),v in seen.items():
        if a!=b:wins[k,a]+=int(v);visits[k,a]+=1
    ratio={(k,a):Fraction(wins[k,a],visits[k,a])for k in range(4)for a in range(7)}
    # Fit best orientation of observed literal ID order using TRAIN only.
    signs={k:max((1,-1),key=lambda s:sum((s*(b-a)>0)==v for (j,a,b),v in seen.items()if j==k and a!=b))for k in range(4)}
    base={}
    for k,a,b in product(range(4),range(7),range(7)):
        diag=seen[k,a,a]
        base[k,a,b]={'win':diag if a==b else ratio[k,a]>ratio[k,b],
            'literal':diag if a==b else signs[k]*(b-a)>0,'true':True,'false':False}
    return base,ratio
