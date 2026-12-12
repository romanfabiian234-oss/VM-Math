"""Signed exact-integer observation forests with three physical measurements.

An observation i either states e_i=x_i outright (parent i, sign +)
or e_i=e_{parent} +/- x_i. Values are evaluated in a finite acyclic
dependency forest. The queried result is SUM(e) or SUM(e)/3, not an
arbitrary other fact mentioned in the prompt. New controlled subgrammar,
not a change to the deployment path or a statement about language.
"""
from itertools import product,combinations,permutations
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,argparse
def ancestors(f,i):
    visited=[]
    while i not in visited:
        visited.append(i)
        if f[i][0]==i:return tuple(visited)
        i=f[i][0]
    return ()
def trees():
    for f in product(*[[(i,1)]+[(j,s)for j in range(3)if i!=j for s in (-1,1)]for i in range(3)]):
        if all(ancestors(f,i)for i in range(3)):yield f
def weights(f):
    # Each signed observation contributes once for every descendant.
    paths=[ancestors(f,i)for i in range(3)]
    assert all(paths)
    return tuple(s*sum(i in p for p in paths)for i,(_,s)in enumerate(f))
def restore(f,x):
    v={}
    for _ in range(3):
        for i,(parent,s)in enumerate(f):
            if parent==i:v[i]=x[i]
            elif parent in v:v[i]=v[parent]+s*x[i]
    if len(v)!=3:raise ValueError('cycle')
    return tuple(v[i]for i in range(3))
def query(c,d,x):
    v=sum(a*b for a,b in zip(c,x,strict=True))
    if v%d==0:return v//d
def fingerprint(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def run():
    import d12xar_symbol as S
    p,_=S.build()
    cases=tuple(product(range(-3,4),repeat=3))
    fs=list(trees());gr=defaultdict(list)
    for f in fs:
        c=weights(f)
        gr[c].append(f)
        for x in cases:
            v=sum(restore(f,x))
            for d in (1,3):
                assert query(c,d,x)==(v//d if v%d==0 else None)
        for order in permutations(range(3)):
            g=tuple((order.index(f[i][0]),f[i][1])for i in order)
            assert weights(g)==tuple(c[i]for i in order)
    assert len(gr)==46 and len(fs)==49
    keys=[(c,d)for c in sorted(gr)for d in [1,3]]
    assert len({tuple(a*3//d for a in c)for c,d in keys})==len(keys)
    snippets=tuple(permutations((3,6,12)))
    vectors=[tuple(query(c,d,x)for x in snippets)for c,d in keys]
    assert len(set(vectors))==len(keys)
    # Finite separators prove inequality. Equality with old addition is
    # the sole one and follows algebraically, not by finite inference.
    signed={tuple(S.D.evaluate(z,x)for x in cases):z for z in p}
    assert len(signed)==80
    common=[(c,d)for c,d in keys if tuple(query(c,d,x)for x in cases)in signed]
    assert common==[((1,1,1),1)]
    # Exact incidental alias under a single positive world is common.
    legal=Counter()
    for c,d in keys:
        for z in p:
            if (c,d)in common and S.E.key((0,1,2,0,0))==S.E.key(z):continue
            found=False;positive=False
            for x in cases:
                y=query(c,d,x)
                if y is None:continue
                v=S.D.evaluate(z,x)
                if v is None or v==y:continue
                found=True
                if min(x)>0:
                    positive=True;break
            legal['signed_common_separation']+=found
            legal['positive_common_separation']+=positive
            legal['all_nonidentical']+=1
    return dict(route='forest_exact_integer_certificate',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        trees=len(fs),distinct_coefficients=len(gr),class_sizes=Counter(map(len,gr.values())),
        keys=len(keys),signature=fingerprint(keys),old=len(signed),old_intersection=common,
        union_size=len(signed)+len(keys)-len(common),worlds=len(cases),direct_replays=len(fs)*len(cases)*2,
        legal_comparisons=legal,snippets=snippets,relabelings=6*len(fs),
        limits='Distinctness proved by separation, addition identity by expansion. Signed exact arithmetic only; no rounding. Common-legal means both functions defined, not necessarily outputs or restored quantities positive. No claim about training or generalization.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();result=run()
    with a.out.open('x')as fo:json.dump(result,fo,indent=2,sort_keys=True)

