"""Exact reverse provenance for swaps, compared with forward replay."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time

from bbh_swaps import exact,parse


def backwards(initial,moves,target):
    for a,b in reversed(moves):
        if a==target:
            target=b
        elif b==target:
            target=a
    return initial[target]


def index(moves):
    grp={}
    for i,(a,b) in enumerate(moves):
        grp.setdefault(a,[]).append((i,b))
        grp.setdefault(b,[]).append((i,a))
    return grp


def indexed(initial,grp,who,limit):
    steps=0
    while who in grp:
        seq=grp[who]
        j=bisect_left(seq,(limit,""))-1
        if j<0:break
        limit,who=seq[j]
        steps+=1
    return initial[who],steps


def sample(n,m,seed):
    r=random.Random(seed)
    actors=[f"obj{i}" for i in range(n)]
    init=dict(zip(actors,range(n),strict=True))
    return init,[tuple(r.sample(actors,2)) for _ in range(m)],[r.choice(actors) for _ in range(80)]


def bench(n,m):
    a,b,q=sample(n,m,57911+n)
    t=time.perf_counter()
    f=exact(a,b)
    forward=time.perf_counter()-t
    t=time.perf_counter()
    plain=[backwards(a,b,x) for x in q]
    reverse=(time.perf_counter()-t)/len(q)
    t=time.perf_counter();g=index(b);build=time.perf_counter()-t
    t=time.perf_counter()
    p=[indexed(a,g,x,len(b)) for x in q]
    with_index=(time.perf_counter()-t)/len(q)
    return {"actor_count":n,"swaps":m,"queries":len(q),"all_methods_agree":all(f[x]==u==v for x,u,(v,_) in zip(q,plain,p,strict=True)),
            "forward_all_wall_s":forward,"reverse_one_mean_wall_s":reverse,"indexed_build_wall_s":build,
            "indexed_one_mean_wall_s":with_index,"indexed_jumps_mean":sum(k for _,k in p)/len(p)}


def run(folder):
    start=time.process_time()
    out={}
    for name,n in (("three",3),("five",5),("seven",7)):
        f=folder/f"tracking_shuffled_objects_{name}_objects.json"
        if f.stat().st_size>240_000:raise ValueError("file_bound")
        c=Counter()
        for row in json.loads(f.read_text())["examples"]:
            try:a,b,q,o=parse(row["input"],n,2)
            except ValueError:
                c["refused"]+=1
                continue
            baseline=exact(a,b)[q]
            projected=backwards(a,b,q)
            picked,k=indexed(a,index(b),q,len(b))
            c["parsed"]+=1
            c["forward_reverse_index_agree"]+=int(baseline==projected==picked)
            c["relevant_swaps"]+=k
            c["all_swaps"]+=len(b)
        out[name]=c
    return {"panels":out,"synthetic_stress":[bench(n,m) for n,m in ((8,2000),(60,6000),(220,12000))],
            "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.folder),sort_keys=True,indent=2)+"\n")
