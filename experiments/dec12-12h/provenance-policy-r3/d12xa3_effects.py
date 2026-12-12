"""Exact local-intervention identifiability on the pre-registered polynomial provenance family."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations,product
from hashlib import sha256
from functools import lru_cache
from math import prod
import argparse,json

SOURCE='f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57'
INPUTS='910d3b71ca40ee8ba5fc34f4b6aa9b1ce8db35d422ae482e4cf925ee81092e81'
MODES=('plus_one','derivative','axes','planes')
COLS=MODES+('stages',)
def key(p):
    return tuple(sorted((m,c) for m,c in p.items() if c))
def mul(p,q):
    out=Counter()
    for i,a in p:
        for j,b in q:
            out[tuple(sorted(i+j))]+=a*b
    return key(out)
def evaluate(p,d):
    return sum(a*prod(d[i] for i in m)for m,a in p)
@lru_cache(maxsize=1024)
def translated(x,p):
    # p in absolute variables; substitute X_i = x_i+h_i without truncation.
    basis=[(((),v),((i,),1)) for i,v in enumerate(x)]
    out=Counter()
    for m,c in p:
        term=(((),c),)
        for i in m:term=mul(term,basis[i])
        out.update(dict(term))
    return key(out)
@lru_cache(maxsize=2048)
def views(p):
    return dict(plus_one=tuple(evaluate(p,tuple(int(j==i) for j in range(3)))for i in range(3)),
       derivative=tuple((m,c) for m,c in p if len(m)==1),
       axes=tuple((m,c)for m,c in p if len(set(m))<=1),
       planes=tuple((m,c)for m,c in p if len(set(m))<=2),stages=p)
def terms(x,steps,g):
    # A separate local-ring evaluator, propagating all h powers through the graph.
    vals=[(((),v),((j,),1))for j,v in enumerate(x)]
    for s,(a,k,b,y) in enumerate(steps):
        p,q=(vals[j] for j in g[2*s:2*s+2])
        assert dict(p).get((),0)==a and dict(q).get((),0)==b
        if k==2:r=mul(p,q)
        else:
            assert k in (0,1)
            out=Counter(dict(p))
            for m,c in q:out[m]+=(-1 if k else 1)*c
            r=key(out)
        assert dict(r).get((),0)==y
        vals.append(r)
    return tuple(vals[3:])
def collision_pairs(sig,truth):
    return sum(c*(c-1)//2 for c in Counter(sig).values())-sum(c*(c-1)//2 for c in Counter(zip(sig,truth)).values())
def counter(p,q):
    diff=Counter(dict(p));diff.subtract(dict(q));f=key(diff)
    support=min((tuple(sorted(set(m))) for m,c in f),key=lambda s:(len(s),s))
    assert support
    deg=max(len(m)for m,c in f)
    for h in product(range(1,deg+2),repeat=len(support)):
        d=tuple(dict(zip(support,h)).get(j,0)for j in range(3))
        a,b=evaluate(p,d),evaluate(q,d)
        if a!=b:return dict(delta=d,answers=[a,b],difference=f)
    raise AssertionError('nonzero bounded polynomial has nonzero value on this grid')
def audit(path):
    raw=path.read_bytes();assert sha256(raw).hexdigest()==SOURCE
    h=sha256();stats=defaultdict(Counter); first={};mix=defaultdict(Counter)
    for line in raw.splitlines():
        x,steps,worlds,y=json.loads(line)
        h.update(json.dumps([x,steps],separators=(',',':')).encode('ascii')+b'\n')
        x=tuple(x)
        pol=tuple(terms(x,steps,g)for g in worlds)
        truth=tuple(p[-1]for p in pol)
        assert all(a==translated(x,tuple((tuple(m),c)for m,c in b))for a,b in zip(truth,y))
        assert len(truth)==len(y)
        z='positive' if all(t[-1]for t in steps) else 'with_zero'
        metrics=Counter(rows=1,ambiguous=int(len(set(truth))>1),graphs=len(worlds),pairs=collision_pairs([0]*len(truth),truth))
        for tap in ('final','all'):
            data={name:tuple(tuple(views(p)[name]for p in (ps if tap=='all' else ps[-1:]))for ps in pol)for name in MODES}
            for name,sig in data.items():
                total=collision_pairs(sig,truth);field=tap+'_'+name
                metrics[field+'_pairs']+=total
                metrics[field+'_rows']+=int(total>0)
                if total and field+'_'+z not in first:
                    i,j=next((i,j)for i,j in combinations(range(len(sig)),2)if sig[i]==sig[j] and truth[i]!=truth[j])
                    first[field+'_'+z]=dict(x=x,steps=steps,g=worlds[i],other=worlds[j],**counter(truth[i],truth[j]))
            A,B,L,M=data.values()
            for i,j in combinations(range(len(truth)),2):
                if truth[i]==truth[j]:continue
                mask=tuple(s[i]==s[j] for s in (A,B,L,M))
                assert (not mask[2] or (mask[0]and mask[1])) and (not mask[3] or mask[2])
                mix[tap][''.join(str(int(b)) for b in mask)]+=1
        for k in ('all',str(len(steps)),z):stats[k].update(metrics)
    assert h.hexdigest()==INPUTS and stats['all']['rows']==8870
    return dict(inputs_sha=INPUTS,labeled_sha=SOURCE,counts=stats,misses_plus_one_derivative_axes_planes=mix,first=first)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--labeled',type=Path)
    a=p.parse_args()
    path=a.labeled or a.out.with_name('d12xa3-material.labeled.jsonl')
    d=audit(path)
    a.out.write_text(json.dumps(dict(route='exact local perturbation bottlenecks under frozen connected transcripts',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),**d),sort_keys=True,indent=1))
if __name__=='__main__':main()
