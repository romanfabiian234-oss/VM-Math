"""Minimum fixed two-site resampling scopes in addition to all single-site scopes.
A two-site update can change either site, both sites or neither, respecting feasibility.
A selected scope grants all conditional ratios at all feasible contexts. Not a sample count.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import permutations,combinations,product
from math import comb
from pathlib import Path
import json,argparse
import d12xa3_components as C
assert C.P.H(Path(C.__file__))=='a40f01dc60c44fcfeb5ae8f39d5ffb99c96db5177e2974afbc3310da163b0bf0'

def tight_blocks(release):
    # release[i] counts sites preceding the first site eligible for mandatory register i.
    assert tuple(sorted(release))==tuple(release) and all(0<=p<=i for i,p in enumerate(release))
    cuts=[i for i,p in enumerate(release) if i==p]+[len(release)]
    return [tuple(range(i,j))for i,j in zip(cuts,cuts[1:])]

def labels(words):
    # Link any two feasible assignments agreeing outside a queried pair. A distance-1
    # link is already free from the point of view of choosing pair types.
    adjacency=defaultdict(list)
    for i,j in combinations(range(len(words)),2):
        scope=tuple(k for k,(a,b)in enumerate(zip(words[i],words[j]))if a!=b)
        assert scope
        if len(scope)<=2:adjacency[scope if len(scope)==2 else ()].append((i,j))
    return adjacency

def connected(n,edges):
    parent=list(range(n));parts=n
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in edges:
        a,b=find(i),find(j)
        if a!=b:parent[a]=b;parts-=1
        if parts==1:return True
    return parts==1

def verify(words,blocks,full=False):
    adj=labels(words)
    inside={pair for b in blocks for pair in combinations(b,2)}
    chosen={pair for b in blocks for pair in zip(b,b[1:])}
    # Pairs changing a free site can have edges too. Check blocked scopes cannot change frozen IDs.
    froz=set().union(*blocks)
    assert not any(set(pair)&froz and pair not in inside for pair in adj)
    assert all(pair in adj for pair in chosen)
    join=lambda u:connected(len(words),(e for p in [(),*u]for e in adj.get(p,())))
    assert join(sorted(chosen))
    pairs=tuple(combinations(range(len(words[0])),2))
    counts=Counter()
    upto=len(pairs)if full else len(chosen)
    for k in range(upto+1):
        for subset in combinations(pairs,k):
            counts['subsets']+=1
            if join(subset):
                assert k>=len(chosen)
                counts['connect']+=1
    return counts,len(chosen)

def small(path):
    hist=Counter();tot=Counter()
    for x,s,g,y in C.checked(path,'labeled'):
        T=C.Structure(x,s)
        blocks=[]
        for v in set(t[-1] for t in s[:-1]):
            ids=[i for i in T.R if s[i-T.n][-1]==v]
            cuts=[i for i,j in enumerate(ids)if len(T.S[j])==len(ids)-i]
            for i,next_i in zip(cuts,cuts[1:]+[len(ids)]):
                blocks.append(tuple(T.S[ids[i]][:next_i-i]))
        assert sorted(t for b in blocks for t in b)==list(T.frozen)
        c,k=verify(g,blocks);tot.update(c);hist[k]+=1
    return dict(minimum_histogram=hist,up_to_optimum=tot)

def inversion(g):
    return sum(a>b for a,b in combinations(g,2))
def distance(g,h):
    return inversion(tuple(h.index(i)for i in g))
def stress():
    progress=Counter();examples=[];digest=sha256()
    for n in range(1,6):
        for release in product(*(range(i+1) for i in range(n))):
            if tuple(sorted(release))!=release:continue
            words=[g for g in permutations(range(n))if all(release[j]<=k for k,j in enumerate(g))]
            digest.update(json.dumps((release,words),separators=(',',':')).encode()+b'\n')
            blocks=tight_blocks(release)
            checks,k=verify(words,blocks,True)
            progress.update(checks);progress['patterns']+=1;progress['words']+=len(words)
            # All-pairs distances via BFS restricted to adjacent transpositions.
            adj=defaultdict(list)
            for pair,edges in labels(words).items():
                if len(pair)==2 and pair[1]==pair[0]+1:
                    for i,j in edges:adj[i].append(j);adj[j].append(i)
            diam=0
            for i in range(len(words)):
                todo=[i];dist={i:0}
                for u in todo:
                    for j in adj[u]:
                        if j not in dist:dist[j]=dist[u]+1;todo.append(j)
                assert len(dist)==len(words)
                for j,w in enumerate(words):
                    assert dist[j]==distance(words[i],w)
                    progress['distances']+=1
                diam=max(diam,max(dist.values()))
            assert diam<=sum(comb(len(b),2) for b in blocks)
            if n>=2 and release[-1]==0:
                # All permutations. Edge log-odds error exactly ln(4), ratio 4 per adjacent inversion.
                assert diam==comb(n,2)
                v=2**diam
                q=[10**15*(v if inversion(g)==0 else 1)if inversion(g)in (0,diam) else 1 for g in words]
                p=[q[i]*4**inversion(w)for i,w in enumerate(words)]
                assert all(max(p[i]*q[j],p[j]*q[i])==4*min(p[i]*q[j],p[j]*q[i])for i in adj for j in adj[i])
                tv=sum(abs(Fraction(a,sum(p))-Fraction(b,sum(q)))for a,b in zip(p,q))/2
                bound=Fraction(v-1,v+1)
                assert 0<=bound-tv<Fraction(1,10**8)
                examples.append(dict(n=n,D=diam,TV=str(tv),upper=str(bound)))
            if release==(0,0,1):
                # Merely choosing a spanning tree is not sufficient in the presence of releases.
                edge=labels(words)
                assert not connected(len(words),edge[(0,1)]+edge[(0,2)])
    return dict(checks=progress,recipe_sha=digest.hexdigest(),epsilon_log4=examples)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--labeled',type=Path);a=p.parse_args()
    path=a.labeled or a.out.with_name('d12xa3-material.labeled.jsonl')
    d=dict(route='minimum fixed conditional scopes and finite stability examples; no fit',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),panel=C.DIGEST['labeled'],small=small(path),abstract=stress())
    a.out.write_text(json.dumps(d,sort_keys=True,indent=1))
