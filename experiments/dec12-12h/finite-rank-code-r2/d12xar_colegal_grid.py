"""Construct pairwise common-legal witnesses for positive, distinct values.

No neural fit or linguistic assumption. Absence in finite search is NOT
a proof of disjointness; unresolved pairs remain explicit.
"""
from pathlib import Path
from hashlib import sha256
from itertools import permutations,combinations_with_replacement
from collections import Counter
import json,argparse
import d12xar_orbit_code as Q
E=Q.E
def catalogue():
    groups={}
    for p in E.plans(3):groups.setdefault(E.domain_key(p),p)
    return tuple(groups),tuple(groups.values())
def grid(bound):
    domains,progs=catalogue()
    remaining=set(combinations_with_replacement(range(len(domains)),2))
    found={}
    for x in permutations(range(1,bound+1),3):
        ok=[i for i,d in enumerate(domains)if E.defined(d,x)]
        for pair in combinations_with_replacement(ok,2):
            if pair in remaining:
                remaining.remove(pair);found[pair]=x
        if not remaining:break
    return found,sorted(remaining)
def run():
    D,P=catalogue()
    data,left=grid(20)
    for (i,j),x in data.items():
        assert all(Q.value(P[k],x)is not None for k in (i,j))
    return dict(route='positive_support_witnesses',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        domains=D,examples=P,found=len(data),pending=left,
        limits='Existence of a shared positive distinct physical input confirmed only for found pairs. No conclusion about unobserved pairs. Distinctness refers to input values, not necessarily outputs.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=run()
    with a.out.open('x')as f:json.dump(d,f,indent=2,sort_keys=True)
