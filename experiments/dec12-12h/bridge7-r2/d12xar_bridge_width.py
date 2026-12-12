"""Width of a shared, query-independent mixture of unary permutation Gibbs laws.
Pure finite certificate; no fits, no oracle model chosen from endpoint metrics.
"""
import argparse,json,itertools,math
from fractions import Fraction as Q
from collections import Counter
from hashlib import sha256
from pathlib import Path
import d12xar_bridge_bound as B

V=range(7)
ALL=tuple(itertools.permutations(V))
SHIFT=tuple(tuple((i+c)%7 for i in V)for c in V)
def incidence(group):
    return tuple(tuple(sum(m[i]==j for m in group)for j in V)for i in V)
def restricted(rows):
    return [m for m in ALL if all(m[i]in rows[i]for i in V)]
def decompose(triple):
    group=[SHIFT[c]for c in triple]
    rows=[{m[i]for m in group}for i in V]
    for a in restricted(rows):
        if a in SHIFT:continue
        rem=[z-{v}for z,v in zip(rows,a)]
        for b in restricted(rem):
            c=tuple(next(iter(z-{v}))for z,v in zip(rem,b))
            if b in SHIFT or c in SHIFT:continue
            arm=(a,b,c)
            assert len(set(arm))==3 and all(sorted(p)==list(V)for p in arm)
            assert incidence(group)==incidence(arm)
            return arm
    raise AssertionError('no decomposition')
def expert(block,base):
    rows=[{SHIFT[c][i]for c in block}for i in V]
    hit=[sum(m[i]in rows[i]for i in V)for m in ALL]
    assert set(m for m,t in zip(ALL,hit)if t==7)=={SHIFT[c]for c in block}
    # Unary logits log(base) inside, zero outside. Exact weights are integers.
    weights=[base**t for t in hit];normal=sum(weights)
    loss=1-Q(len(block)*base**7,normal)
    assert 0<loss<=Q(5040-len(block),len(block)*base)
    return [Q(w,normal)for w in weights]
def certify():
    old=B.certify()
    assert old['H_over_D_max']=='8/7'and old['nonconstant_D_min']==7
    decomps=[(t,decompose(t))for t in itertools.combinations(V,3)]
    assert len(decomps)==35
    # With a missed member m, 1/7 - delta <= P[m] + 8 delta/7.
    # Its mass is <= leakage / 3 and leakage <= (14/7) delta.
    bound=Q(1,7)/(1+Q(8,7)+Q(2,3))
    assert bound==Q(3,59)>Q(1,20)
    base=2**20
    # Check every possible singleton and pair before fixing the partition.
    for block in itertools.chain(itertools.combinations(V,1),itertools.combinations(V,2)):
        rows=[{SHIFT[c][i]for c in block}for i in V]
        assert set(restricted(rows))=={SHIFT[c]for c in block}
    blocks=((0,1),(2,3),(4,5),(6,))
    q=[Q(0)for _ in ALL]
    for block in blocks:
        for k,p in enumerate(expert(block,base)):q[k]+=Q(len(block),7)*p
    assert sum(q)==1
    tv=sum(abs(p-(Q(1,7)if m in SHIFT else 0))for m,p in zip(ALL,q))/2
    assert 0<tv<=Q(5039,base)<Q(1,20)
    return dict(route='bridge7-width-certificate',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
      bound_sha=sha256(Path(B.__file__).read_bytes()).hexdigest(),triple_replacements=decomps,
      expert_support_checks=28,mixture_leq3_TV_lower_bound=str(bound),required_TV='1/20',
      blocks=blocks,base=base,mixture4_map_TV=str(tv),mixture4_map_TV_float=float(tv),
      mixture4_universal_endpoint_TV_upper=str(Q(5039,base)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    r=certify()
    if a.out:
        with a.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)
    else:print(json.dumps(r))

