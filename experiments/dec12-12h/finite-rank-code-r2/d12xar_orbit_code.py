"""Semantic probe codebook for exact signed three-leaf functions.

The response to an unordered triple is a multiset over all six role
assignments, not a prediction, executable answer or equality assumption.
"""
from itertools import permutations,combinations_with_replacement,combinations
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256,sha1
import argparse,json,sys
def vetted():
    parent=Path(__file__).resolve().parent/'d12xar_math'
    for file,digest in [('d12s_integer_plan_classes.py','603a9e56221f2c558ce380217e5ec704ebe60570'),
      ('d12s_integer_plan_extended.py','4cb8bd98baa2a330833a873e4b76239f22d1812d')]:
        x=(parent/file).read_bytes()
        if sha1(b'blob '+str(len(x)).encode()+b'\x00'+x).hexdigest()!=digest:
            raise ValueError('invalid Git source '+file)
    sys.path.insert(0,str(parent))
    import d12s_integer_plan_extended as E
    assert Path(E.__file__).parent==parent and Path(E.old.__file__).parent==parent
    return E
E=vetted()
def op(a,b,o):
    if o==0:return a+b
    if o==1:return a-b
    if o==2:return a*b
    if b!=0 and a%b==0:return a//b
def value(p,x):
    i,j,k,u,v=p
    z=op(x[i],x[j],u)
    if z is None:return
    if v<4:return op(z,x[k],v)
    return op(x[k],z,1 if v==4 else 3)
def orbit(p):
    return frozenset(E.key(tuple(q[i]for i in p[:3])+p[3:])for q in permutations(range(3)))
def code(vals,x,kind):
    # Count undefined outcomes separately. Output categories do not
    # distinguish which permutation produced them.
    def token(y):
        if y is None:return ('undef',)
        if kind=='legal':return ('ok',)
        if kind=='sign':return ('sign',(y>0)-(y<0))
        if kind=='rank':return ('rank',(y>0)-(y<0),sum(y>q for q in x),sum(y==q for q in x))
        if kind=='value':return ('value',y)
        raise ValueError(kind)
    return tuple(sorted(token(y)for y in vals))
def bank():
    groups=defaultdict(list)
    for p in E.plans():groups[orbit(p)].append(p)
    assert len(groups)==20
    return list(groups.values())
def table(groups,worlds,kinds):
    out={name:[]for name in kinds}
    for x in worlds:
        options={k:[]for k in kinds}
        for group in groups:
            reference=None
            for p in group:
                vals=tuple(value(p,xx)for xx in permutations(x))
                assert all((v is not None)==E.defined(E.domain_key(p),xx)for v,xx in zip(vals,permutations(x)))
                d={k:code(vals,x,k)for k in kinds}
                if reference is not None:assert d==reference
                else:reference=d
            for k in kinds:options[k].append(reference[k])
        for k in kinds:out[k].append(options[k])
    return out
def diagnostic(items,worlds):
    d=Counter({ij:0 for ij in combinations(range(20),2)})
    splits=[]
    for row in items:
        different={ij for ij in d if row[ij[0]]!=row[ij[1]]}
        d.update(different);splits.append(different)
    frontier={ij for ij,n in d.items()if n}
    selected=[]
    while frontier:
        idx=max(range(len(worlds)),key=lambda j:len(splits[j]&frontier))
        assert splits[idx]&frontier
        selected.append(worlds[idx]);frontier-=splits[idx]
    return dict(distinct=len(set(zip(*items))),separated=sum(n>0 for n in d.values()),
        min_world_distance=min(d.values()),greedy_cover=selected)
def run():
    groups=bank();tests={};probes=0
    for tag,inputs in [('positive',range(1,7)),('signed',range(-2,3))]:
        worlds=list(combinations_with_replacement(inputs,3))
        tables=table(groups,worlds,['legal','sign','rank','value'])
        tests[tag]={k:diagnostic(v,worlds)for k,v in tables.items()}
        probes+=len(worlds)*144*6
    return dict(route='s3_unordered_semantic_codebook',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        group_sizes=list(map(len,groups)),groups=len(groups),probes=probes,results=tests,
        limits='Finite distinctions under a fixed signed exact grammar only. Greedy cover not claimed minimal. No fit, no source texts, no held use.')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    with a.out.open('x')as f:json.dump(run(),f,indent=2,sort_keys=True)
if __name__=='__main__':main()
