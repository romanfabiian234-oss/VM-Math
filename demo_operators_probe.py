"""Full reference tables for indistinguishable, query-invariant and unknown aliases."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from demo_operators import apply,extract,infer,OPS


def lookup(x,y):
    return dict(zip(OPS,(x+y,x-y,y-x,x*y,x/y if y else None,y/x if x else None,y)))


def scenario(seed, mode, count):
    r=random.Random(seed)
    for j in range(count):
        alias=f'nonce{j}'
        use1=Q(r.randrange(2,11))
        state=(Q(r.randrange(2,20)),Q(r.randrange(2,20)))
        symbol=r.choice(OPS)
        if mode=='identified':
            demos={alias:((Q(2),Q(3),lookup(Q(2),Q(3))[symbol]),)}
            calls=((0,0,alias,use1),(1,0,alias,Q(3)))
        elif mode=='ambiguous':
            demos={alias:((Q(2),Q(1),Q(2)),)}
            calls=((0,0,alias,use1),)
        elif mode=='invariant':
            demos={alias:((Q(2),Q(1),Q(2)),)}
            calls=((0,0,alias,Q(1)),)
        elif mode=='contradictory':
            demos={alias:((Q(2),Q(3),Q(111)),)}
            calls=((0,0,alias,use1),)
        else:
            demos={}
            calls=((1,0,alias,use1),(0,0,alias,Q(3)))
        yield state,calls,0,demos


def reference(state,calls,target,demos):
    aliases=sorted({a for _,_,a,_ in calls})
    vals=set()
    if any(not any(all(lookup(x,y)[op]==z for x,y,z in rows) for op in OPS)
           for rows in demos.values()):
        return 'contradictory',frozenset()
    for ops in product(OPS,repeat=len(aliases)):
        mapping=dict(zip(aliases,ops))
        if not all(all(lookup(x,y)[mapping[a]]==z for x,y,z in examples) for a,examples in demos.items()):
            continue
        v=list(state)
        for dst,src,alias,k in calls:
            q=lookup(v[src],k)[mapping[alias]]
            if q is None:
                return 'unresolved',frozenset()
            v[dst]=q
        vals.add(v[target])
    return 'proved' if len(vals)==1 else 'ambiguous',frozenset(vals)


def run():
    t,cpu=perf_counter(),process_time()
    results={}
    for i,k in enumerate(('identified','ambiguous','invariant','contradictory','unconstrained')):
        row=Counter(cases=0,exact=0,proved=0,ambiguous=0,unresolved=0,contradictory=0,
                    whole_alias_unique=0)
        for v,p,q,d in scenario(972512+i*832,k,192):
            b=infer(v,p,q,d)
            row['cases']+=1
            row[b.status]+=1
            row['exact']+=(b.status,b.values)==reference(v,p,q,d)
            row['whole_alias_unique']+=len(d)==1 and all(len(extract(m))==1 for m in d.values())
        results[k]=dict(row)
    return dict(panels=results,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in data['panels'].values())
