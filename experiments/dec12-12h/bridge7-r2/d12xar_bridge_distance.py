"""An additive evidence code for a single consistent bridge.
Coordinates are F7 residue values, not storage symbol indices. Caller must
first unshift each answer, coalesce repeated presentations or reject conflict,
and convert destination IDs through the known field table.
"""
from functools import lru_cache
from itertools import permutations,combinations,product
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse,json

V=tuple(range(7))
QUERIES=tuple((i,i+1,-1)for i in range(6))+((6,0,1),(0,1,1),(5,6,1))
def form(x):
    return tuple((x[i]+s*x[j])%7 for i,j,s in QUERIES)
def encode(m):
    if type(m)is not tuple or len(m)!=7 or any(type(x)is not int for x in m)or set(m)!=set(V):
        raise ValueError('permutation in field coordinates')
    return form(m)
@lru_cache(None)
def codebook():
    return tuple((m,encode(m))for m in permutations(V))
def decode(received,errors):
    """All possible maps for at most errors substitutions among nonmissing slots.
    Never silently picks a nearest map or imputes a missing value.
    """
    if type(received)is not tuple or len(received)!=9 or any(
            x is not None and (type(x)is not int or x not in V)for x in received):raise ValueError('alphabet')
    if type(errors)is not int or not 0<=errors<=9:raise ValueError('budget')
    known=[(i,x)for i,x in enumerate(received)if x is not None]
    candidates=[m for m,word in codebook()if sum(word[i]!=x for i,x in known)<=errors]
    if not candidates:return 'inconsistent',()
    return ('unique'if len(candidates)==1 else 'ambiguous'),tuple(candidates)
def mutate(u,v,js):
    return tuple(y if k in js else x for k,(x,y)in enumerate(zip(u,v)))
def verify():
    # Check every nonzero zero-sum displacement (a superset of pair differences).
    hist=Counter()
    for v in product(V,repeat=6):
        d=(*v,-sum(v)%7)
        if not any(d):continue
        code=form(d)
        h=sum(x!=0 for x in code)
        assert h>=3
        hist[h]+=1
    assert sum(hist.values())==7**6-1
    # Finite radius-1 balls all disjoint. Treat known erasures as projections.
    seen=set()
    for m,word in codebook():
        assert word not in seen;seen.add(word)
        for i,value in enumerate(word):
            for y in V:
                if y==value:continue
                v=word[:i]+(y,)+word[i+1:]
                assert v not in seen;seen.add(v)
    assert len(seen)==5040*55
    erasures=0
    for i,j in combinations(range(9),2):
        assert len({w[:i]+w[i+1:j]+w[j+1:]for m,w in codebook()})==5040
        erasures+=1
    # Shift by one. The first seven equations differ ONLY at the chord;
    # augmented words differ precisely on all three sums.
    m=tuple(V);n=m[1:]+m[:1]
    a=encode(m);b=encode(n)
    assert [i for i,(x,y)in enumerate(zip(a,b))if x!=y]==[6,7,8]
    assert decode(a,0)==('unique',(m,))
    assert decode(mutate(a,b,{7}),1)==('unique',(m,))
    assert decode((None,None)+a[2:],0)==('unique',(m,))
    # Budget violation can silently point to a different codeword.
    two=mutate(a,b,{6,7})
    assert decode(two,1)==('unique',(n,))
    kind,possible=decode(two,2)
    assert kind=='ambiguous'and m in possible and n in possible
    kind,mixed=decode(a[:6]+(None,a[7],b[8]),1)
    assert kind=='ambiguous'and m in mixed and n in mixed
    kind,missing=decode(a[:6]+(None,)*3,0)
    assert kind=='ambiguous'and len(missing)==7
    assert decode(two,0)==('inconsistent',())
    assert len(decode((None,)*9,0)[1])==5040
    bad=[(a[:8],0),(list(a),0),((True,)+a[1:],1),((7,)+a[1:],0),(a,-1),(a,True),(a,1.0)]
    for args in bad:
        try:decode(*args)
        except ValueError:pass
        else:raise AssertionError('input')
    return dict(route='bridge7-query-code',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        queries=QUERIES,nonzero_displacements=sum(hist.values()),weight_histogram=sorted(hist.items()),
        maps=len(codebook()),minimum_distance=3,distinct_zero_or_one_error_words=len(seen),
        two_erasure_projections=erasures,three_erasures_candidates=len(missing),
        two_substitutions_candidates=len(possible),mixed_candidates=len(mixed),invalid_rejected=len(bad))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    r=verify()
    if a.out:
        with a.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)
    else:print(json.dumps(r))

