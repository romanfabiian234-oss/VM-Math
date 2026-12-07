"""Global all-different order support, independent of natural-language parsing."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path
import random
import resource
import time

NMAX=7

def solve(n,before,at):
    if type(n) is not int or not 2<=n<=NMAX or len(before)>n*n or len(at)>n:
        raise ValueError("bounds")
    req=[0]*n
    slots={}
    for u,v in [*before,*at]:
        if not all(type(i) is int and 0<=i<n for i in (u,v)):
            raise ValueError("unbound object or position")
    for u,v in before:req[v]|=1<<u
    for u,p in at:
        if u in slots and slots[u]!=p:
            return 0,[set() for _ in range(n)],0
        slots[u]=p
    rev={}
    for u,p in slots.items():
        if p in rev and rev[p]!=u:
            return 0,[set() for _ in range(n)],0
        rev[p]=u
    complete=(1<<n)-1

    def next_items(mask):
        p=mask.bit_count()
        opts=(rev[p],) if p in rev else range(n)
        for u in opts:
            if not mask & (1<<u) and req[u]&~mask==0 and slots.get(u,p)==p:
                yield u

    @lru_cache(None)
    def count(mask):
        if mask==complete:return 1
        return sum(count(mask|(1<<u)) for u in next_items(mask))

    ways=count(0)
    ranks=[set() for _ in range(n)]
    seen=set()
    def visit(mask):
        if mask in seen or not count(mask):return
        seen.add(mask)
        for u in next_items(mask):
            next_mask=mask|(1<<u)
            if count(next_mask):
                ranks[u].add(mask.bit_count())
                visit(next_mask)
    if ways:visit(0)
    return ways,ranks,count.cache_info().currsize


def permute(n,before,at):
    count=0
    ranks=[set() for _ in range(n)]
    for position in permutations(range(n)):
        if all(position[u]<position[v] for u,v in before) and all(position[u]==p for u,p in at):
            count+=1
            for u,p in enumerate(position):ranks[u].add(p)
    return count,ranks


def audit():
    start=time.process_time()
    rng=random.Random(66551)
    output={}
    for n in (3,5,7):
        c=Counter(n=120)
        for i in range(120):
            order=rng.sample(range(n),n)
            pairs=[(u,v) for p,u in enumerate(order) for v in order[p+1:]]
            edges=rng.sample(pairs,rng.randint(1,len(pairs)))
            fixed=[(u,order.index(u)) for u in rng.sample(order,rng.randrange(n))]
            if i%7==0:
                u,v=edges[0];edges.append((v,u))
            if i%11==0 and len(fixed)>1:
                fixed[-1]=(fixed[-1][0],fixed[0][1])
            ways,rank,states=solve(n,edges,fixed)
            known_w,known_rank=permute(n,edges,fixed)
            c["exact_comparison"]+=int((ways,rank)==(known_w,known_rank))
            c["inconsistent"]+=int(ways==0)
            c["unique_order"]+=int(ways==1)
            c["some_positions_forced_in_nonunique_order"]+=int(ways>1 and any(len(x)==1 for x in rank))
            c["max_dp_states"]=max(c["max_dp_states"],states)
        output[n]=c
    return {"panels":output,"seed":66551,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")
