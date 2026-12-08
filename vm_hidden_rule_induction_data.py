"""Original finite hidden-rule episodes. Grammar/oracle are offline only.

A demonstration is [input triple, scalar output]; query is a different input
triple. Pass neither source IDs nor any function in this file to a model prompt.
"""
from collections import namedtuple
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
from random import Random


DOMAIN=tuple(product(range(-2,3),repeat=3))
_I={x:j for j,x in enumerate(DOMAIN)}
_LABELS=tuple(range(-7,8))
_REMAPS=tuple(tuple(_I[tuple(x[i] for i in p)] for x in DOMAIN)
              for p in permutations(range(3)))
_Rule=namedtuple('_Rule','code ident first_witness second_witness')
_Catalog=namedtuple('_Catalog','rules masks pool all_bits')


def _orbit_bytes(code):
    return min(bytes(code[j] for j in remap) for remap in _REMAPS)


def semantic_orbit(outputs):
    """Canonical 125-output tuple under all permutations of the three slots.

    Input vector is indexed by lexicographic DOMAIN order. Elements are signed
    outputs, not the +7 byte encoding used for hashes.
    """
    outputs=tuple(outputs)
    if len(outputs)!=len(DOMAIN) or any(type(v) is not int or v not in _LABELS for v in outputs):
        raise ValueError('expected a complete bounded behavior vector on DOMAIN')
    return tuple(v-7 for v in _orbit_bytes(bytes(v+7 for v in outputs)))


def behavior_partition(outputs):
    """Whole-orbit source split: byte <53 dev; 53..204 train; >=205 held.

    Hash the canonical orbit encoded with byte value y+7. All three source
    pools remain in the exact version-space universe for every query.
    """
    return _partition_bytes(bytes(y+7 for y in semantic_orbit(outputs)))


def _partition_bytes(orbit):
    h=sha256(orbit).digest()[0]
    return 'dev' if h<53 else 'held' if h>=205 else 'train'


def _arms(i,j,k):
    return tuple(tuple(v+7 for v in branch) for branch in zip(*(
        (x[i]+x[k],x[i]-x[k],x[j]+x[k],x[j]-x[k],
         x[j]-x[i],x[k]+1,1-x[k],x[i]-1) for x in DOMAIN)))


@lru_cache(maxsize=1)
def _catalog():
    emitted={}
    indexes=range(len(DOMAIN))
    for i,j,k in permutations(range(3)):
        ys=_arms(i,j,k)
        for subtract in (False,True):
            if not subtract and i>j:
                continue
            for use_zero in (True,False):
                pairs=[(x[i]-x[j] if subtract else x[i]+x[j],0 if use_zero else x[k])
                       for x in DOMAIN]
                for relation in range(3):
                    choose=tuple((a<b) if relation==0 else (a<=b) if relation==1 else (a==b)
                                 for a,b in pairs)
                    for l,r in permutations(ys,2):
                        code=bytes(l[k] if choose[k] else r[k] for k in indexes)
                        first=tuple(k for k in indexes if choose[k] and l[k]!=r[k])
                        second=tuple(k for k in indexes if not choose[k] and l[k]!=r[k])
                        old=emitted.get(code)
                        if old is None or not all(old):
                            emitted[code]=(first,second)
    mask=[[0 for _ in _LABELS] for _ in DOMAIN]
    rules=[]
    pool={'train':[],'dev':[],'held':[]}
    for i,(code,(a,b)) in enumerate(sorted(emitted.items())):
        digest=sha256(code).hexdigest()
        split=_partition_bytes(_orbit_bytes(code))
        rr=_Rule(code,digest[:16],a,b)
        rules.append(rr)
        if a and b:
            pool[split].append(i)
        for k,y in enumerate(code):
            mask[k][y]|=1<<i
    assert len({r.ident for r in rules})==len(rules)
    return _Catalog(tuple(rules),tuple(map(tuple,mask)),
                    {k:tuple(v) for k,v in pool.items()},(1<<len(rules))-1)


def _version(cat, pairs):
    m=cat.all_bits
    for k,value in pairs:
        m&=cat.masks[k][value+7]
    return m


def _poss(cat, mask, q):
    return tuple(y for y,b in zip(_LABELS,cat.masks[q],strict=True) if mask&b)


def version_outputs(demos,query):
    """Exhaustive exact finite version-space outputs; only offline labeling."""
    pairs=[]
    for x,y in demos:
        if type(y) is not int or y not in _LABELS or tuple(x) not in _I:
            raise ValueError('demonstration outside grammar domain')
        pairs.append((_I[tuple(x)],y))
    if tuple(query) not in _I:
        raise ValueError('query outside grammar domain')
    cat=_catalog()
    return _poss(cat,_version(cat,pairs),_I[tuple(query)])


def inventory():
    """Compact semantic catalog counts for independent offline checks."""
    cat=_catalog()
    return dict(behaviors=len(cat.rules),eligible_train=len(cat.pool['train']),
                eligible_dev=len(cat.pool['dev']),eligible_held=len(cat.pool['held']),cube=len(DOMAIN))


def _ordinary_demos(rule, rng, n):
    k=[rng.choice(rule.first_witness),rng.choice(rule.second_witness)]
    k.extend(rng.sample([j for j in range(len(DOMAIN)) if j not in k],n-2))
    rng.shuffle(k)
    return tuple((j,rule.code[j]-7) for j in k)


def _show_arms(pairs,rule):
    keys={k for k,_ in pairs}
    return bool(keys.intersection(rule.first_witness) and keys.intersection(rule.second_witness))


def _draft(family, cat, pool, rng):
    first=rng.choice(pool)
    rule=cat.rules[first]
    if family=='one_evidence_flip':
        second=rng.choice(pool)
        if first==second:
            return None
        alternative=cat.rules[second]
        shared=[j for j,(a,b) in enumerate(zip(rule.code,alternative.code)) if a==b]
        diff=[j for j,(a,b) in enumerate(zip(rule.code,alternative.code)) if a!=b]
        n=rng.choice((4,5,6))
        if len(shared)<n-1 or len(diff)<2:
            return None
        keys=rng.sample(shared,n-1)
        pivot=rng.choice(diff)
        keys.insert(rng.randrange(n),pivot)
        d=tuple((j,rule.code[j]-7) for j in keys)
        e=tuple((j,alternative.code[j]-7) for j in keys)
        if not (_show_arms(d,rule) and _show_arms(e,alternative)):
            return None
        u,v=_version(cat,d),_version(cat,e)
        rng.shuffle(diff)
        for q in diff:
            if q!=pivot and len(_poss(cat,u,q))==len(_poss(cat,v,q))==1:
                return (d,q,first),(e,q,second)
        return None

    n=rng.choice((4,5)) if family=='query_ambiguity' else rng.choice((5,6,7))
    d=_ordinary_demos(rule,rng,n)
    ids={k for k,_ in d}
    m=_version(cat,d)
    candidates=[j for j in range(len(DOMAIN)) if j not in ids]
    rng.shuffle(candidates)
    uniques=[]
    others=[]
    for q in candidates:
        p=_poss(cat,m,q)
        if len(p)==1:
            uniques.append((q,p[0]))
        elif p:
            others.append(q)
    if not uniques:
        return None
    q,y=uniques[0]
    if family=='query_contrast':
        for r,z in uniques[1:]:
            if z!=y:
                return (d,q,first),(d,r,first)
        return None
    if family=='query_ambiguity':
        return ((d,q,first),(d,others[0],first)) if others else None
    assert family=='conflict_evidence'
    # Edit a single valid-looking observation, not duplicate x or an
    # impossible-in-isolation target. Keep the exact query unchanged.
    slots=list(range(len(d)));rng.shuffle(slots)
    for i in slots:
        point,value=d[i]
        rest=_version(cat,d[:i]+d[i+1:])
        choices=[z for z,m in zip(_LABELS,cat.masks[point],strict=True)
                 if z!=value and m and not rest&m]
        if choices:
            inconsistent=d[:i]+((point,rng.choice(choices)),)+d[i+1:]
            return (d,q,first),(inconsistent,q,None)
    return None


def _episodes(seed, parents, split):
    if type(seed) is not int or type(parents) is not int or not 1<=parents<=512:
        raise ValueError('expected integer seed and 1..512 parent groups')
    cat=_catalog()
    rng=Random(seed ^ (0xC318524F if split=='train' else 0x18AFD018))
    seen=set()
    families=('query_contrast','one_evidence_flip','query_ambiguity','conflict_evidence')
    out=[]
    for i in range(parents):
        f=families[i%len(families)]
        for _ in range(2000):
            pair=_draft(f,cat,cat.pool[split],rng)
            if pair is None:
                continue
            fingerprint=[(tuple(sorted(d)),q) for d,q,_ in pair]
            if len(set(fingerprint))==2 and seen.isdisjoint(fingerprint):
                seen.update(fingerprint)
                break
        else:
            raise RuntimeError(f'unable to draw {split} {f} group {i}')
        parent=f'hidden-rule-{split}-{seed}-{i:03d}'
        if rng.randrange(2):
            pair=pair[::-1]
        for v,(d,q,b) in zip('ab',pair):
            possible=_poss(cat,_version(cat,d),q)
            status='unique' if len(possible)==1 else 'ambiguous' if possible else 'contradictory'
            assert (b is None)==(status=='contradictory')
            if b is not None:
                assert _show_arms(d,cat.rules[b])
            out.append(dict(id=parent+'-'+v,parent=parent,
                demos=[[list(DOMAIN[j]),y] for j,y in d],query=list(DOMAIN[q]),
                answer=possible[0] if status=='unique' else None,status=status,
                family=f,rule_id=None if b is None else cat.rules[b].ident))
    return out


def training_rows(seed,parents=256):
    """Generated TRAIN episodes only; two sibling rows per parent."""
    return _episodes(seed,parents,'train')


def development_rows(seed,parents=32):
    """Generated dev only; entire source behavior orbits disjoint from TRAIN."""
    return _episodes(seed,parents,'dev')
