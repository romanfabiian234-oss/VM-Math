"""Frozen two-clause instruction grammar and TRAIN-only corruption channel."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import argparse,itertools,json,random
import d12xar_ordered_code as C
import d12xar_ordered_five as F

SEEDS=(1279,3181,5279)
NAMES=('red','green','blue','mid')
OPS=('sum','difference','product','quotient')
RENDER=('record {op} of {a} and {b} as {to}',
        '{to} is the {op} of {a} and {b}',
        'take {a} then {b} for {op} producing {to}',
        'with {a} and {b} use {op} for {to}')
HELD=((3,2),(0,5),(2,1),(1,3))
ARMS=('clean','full_group','full_point','mcar_group','mcar_point','mnar_group','mnar_point','mnar_blind','mnar_ce','mnar_mask','mnar_shuffle','mnar_bag')
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def layout(cross):
    return [(a,b,r)for a,b,r in itertools.product(range(4),range(4),range(2))if (a+b)%2==int(cross)]
def unpack(p):
    i,j,k,u,v=p
    return ((u,i,j),((1,3)[v-4],k,3)if v>=4 else(v,3,k))
def sentence(p,layout):
    a,b,r=layout;both=[]
    for t,dest,(o,x,y)in zip((a,b),('mid','goal'),unpack(p)):
        both.append(RENDER[t].format(op=OPS[o],a=NAMES[x],b=NAMES[y],to=dest))
    if r:both.reverse()
    return ' ; '.join(both)
def vocab():
    # Grammar primitives; no held examples or task-derived dictionary.
    words=set((*NAMES,*OPS,'goal'))
    for r in RENDER:words.update(w for w in r.split()if '{'not in w)
    return sorted(words)
def clauses(s):
    parts=[x.split()for x in s.split(' ; ')]
    if len(parts)!=2 or any(len(p)!=8 for p in parts)or sum('goal'in p for p in parts)!=1:raise ValueError('clause')
    return sorted(parts,key=lambda p:'goal'in p)
def parse(s):
    # Exact control for the declared generated grammar only.
    out=[]
    for dest,p in zip(('mid','goal'),clauses(s)):
        form={'record':0,dest:1,'take':2,'with':3}[p[0]]
        op,x,y=[p[i]for i in ((1,3,5),(3,5,7),(5,1,3),(5,1,3))[form]]
        if RENDER[form].format(op=op,a=x,b=y,to=dest)!=' '.join(p):raise ValueError('grammar')
        out.append((OPS.index(op),NAMES.index(x),NAMES.index(y)))
    (u,i,j),(v,a,b)=out
    if a==3:k=b
    elif b==3 and v in (1,3):k=a;v=(4 if v==1 else 5)
    else:raise ValueError('stage')
    if sorted((i,j,k))!=[0,1,2]:raise ValueError('operands')
    return i,j,k,u,v
def split():
    train={};held={}
    groups=defaultdict(list)
    for p in C.P:groups[C.algebra(p)].append(p)
    for i,g in enumerate(groups.values()):
        flags={p[-2:]in HELD for p in g}
        assert len(flags)==1
        (held if flags.pop()else train)[i]=g
    return train,held
def channel(rows,seed):
    rng=random.Random(seed+200000);records=[]
    for i,g in rows.items():
        orig=tuple(F.encode(C.answer(g[0],x))for x in C.POSITIVE)
        for p in g:assert orig==tuple(F.encode(C.answer(p,x))for x in C.POSITIVE)
        h=rng.randrange(9);shift=rng.randrange(1,5)
        full=[(v+shift)%5 if j==h else v for j,v in enumerate(orig)]
        erased=[rng.random()<.4 for _ in orig]
        mcar=[-1 if e else y for e,y in zip(erased,full)]
        mnar=[-1 if x==4 else y for x,y in zip(orig,mcar)]
        records.append(dict(group=i,full=full,mcar=mcar,mnar=mnar))
    return records
def schedule(train,seed):
    rng=random.Random(seed+400000)
    rows=[[]for _ in range(192)]
    for i,g in train.items():
        forms=[sentence(p,t)for p,t in itertools.product(g,layout(False))]
        assert len(forms)==len(set(forms))and len(rows)%len(forms)==0
        seq=forms*(len(rows)//len(forms));rng.shuffle(seq)
        for row,s in zip(rows,seq):row.append(s)
    return rows
def inputs(seed):
    tr,he=split()
    return dict(train=sorted(tr),evidence=channel(tr,seed),texts=schedule(tr,seed))
def check(out):
    train,held=split()
    assert len(train)+len(held)==80 and len(train.keys()&held.keys())==0
    assert sum(map(len,held.values()))==24
    texts=set();counts={};seals=[]
    for label,groups in (('train',train),('held',held)):
        for cross in (False,True):
            n=len(texts)
            for g in groups.values():
                for p,t in itertools.product(g,layout(cross)):
                    s=sentence(p,t);assert s not in texts and parse(s)==p and set(' '.join(sum(clauses(s),[])).split())<=set(vocab())
                    texts.add(s)
            counts[label+('_cross'if cross else'_same')]=len(texts)-n
    for seed in SEEDS:
        q=inputs(seed)
        with out.with_suffix(f'.{seed}.private.json').open('x')as f:json.dump(q,f,separators=(',',':'),sort_keys=True)
        seals.append(digest(q))
    return dict(route='instruction-grammar-channel',source_sha=sha(__file__),code=sha(C.__file__),codec=sha(F.__file__),
        protocol=sha('d12xar_instruction_protocol.md'),classes=[len(train),len(held)],train=sorted(train),counts=counts,
        multiplicity={k:dict(Counter(map(len,g.values())))for k,g in [('train',train),('held',held)]},seals=seals,
        seeds=SEEDS,arms=ARMS)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');args=p.parse_args()
    r=check(args.out)
    with args.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)

