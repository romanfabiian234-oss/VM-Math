"""Factor labels for exact chart ranking, not a new arithmetic executor.

Signed Laurent interactions encode rational value only. In particular they
do not certify the domain of exact intermediate division. A reciprocal
flag is required for a binomial denominator. All aliases are retained.
"""
from itertools import combinations
from collections import defaultdict,Counter
from functools import lru_cache
import d12xar_nested_tilt as N
B=N.B
@lru_cache(5040)
def factors(p):
    rat=B.ext.rational_key(p)
    reverse=len(rat)==3
    if reverse:
        tag,num,poly=rat
        assert tag=='polynomial_denominator'and len(num)==1
        denom,s=num[0]
        assert abs(s)==1
        numerator=[(m,c*s)for m,c in poly]
    else:numerator,denom=rat
    terms=[];weights=defaultdict(set);nodes=defaultdict(list);links={}
    for mask,sign in numerator:
        slots=sorted(i for i in p[:3]if (mask^denom)&(1<<i))
        assert slots and abs(sign)==1
        row=[]
        for i in slots:
            weight=-1 if denom&(1<<i)else 1
            weights[i].add(weight)
            nodes[i].append(sign);row.append((i,weight))
        for edge in combinations(slots,2):
            assert edge not in links
            links[edge]=sign
        terms.append((tuple(row),sign))
    assert set(weights)==set(p[:3])and all(len(a)==1 for a in weights.values())
    assert all(len(v)<=2 for v in nodes.values())
    return int(reverse),tuple(sorted(terms)),tuple((i,next(iter(weights[i])),tuple(sorted(nodes[i])))for i in sorted(weights)),tuple(sorted(links.items()))
PATTERNS=((1,),(-1,),(1,1),(-1,1),(-1,-1))
def signature(n,p):
    inv,terms,nodes,edges=factors(p)
    exp=[0]*n;roles=[0]*n
    for i,v,sign in nodes:
        exp[i]=v
        roles[i]=1+PATTERNS.index(sign)+5*(v==-1)
    links=dict(edges);pair=tuple(links.get(u,0)for u in combinations(range(n),2))
    co=tuple(abs(s)for s in pair)
    return dict(inv=inv,number=sum(co),co=co,edge=pair,power=tuple(exp),role=tuple(roles),
       structure=(inv,tuple(exp),co),full=(inv,tuple(roles),pair))
def verify(n):
    groups=defaultdict(set);full=defaultdict(set);code=defaultdict(set);raw=defaultdict(set)
    hist=Counter();used=set()
    for p in B.lattice(n):
        v=signature(n,p);rat=B.ext.rational_key(p);identity=B.ext.key(p)
        groups[rat].add(v['full']);code[v['full']].add(rat)
        raw[identity].add(v['full']);full[v['full']].add(identity)
        hist[v['number']]+=1;used.update(v['role'])
    assert all(len(s)==1 for g in (groups,code,raw)for s in g.values())
    return dict(n=n,programs=len(B.lattice(n)),functions=len(raw),codes=len(code),
        multiplicity=Counter(map(len,full.values())),edge_density=hist,role_ids=sorted(used))
