"""Full-world tests and matched marginal comparison for two ledgers."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from ledger_joint import joint,marginals


def forward(w,target,base):
    out=[]
    for bits in product((0,1),repeat=len(w)):
        a,b,c=base,0,0
        for (u,v,t),k in zip(w,bits):
            if k:
                a+=t
                b+=u
                c+=v
        if (b,c)==target:
            out.append(a)
    return (min(out),max(out)) if out else None


def panel(seed,kind,count):
    r=random.Random(seed)
    for _ in range(count):
        base=r.randint(-15,15)
        if kind=='conflict':
            w=tuple((a,2*a,c) for a,c in [(-5,3),(-2,-8),(1,12),(3,-1),(5,7),(9,-9),(11,13)])
            obs=r.choice([(0,2),(-1,0),(2,0),(0,-2)])
        elif kind=='joint_affine':
            w=tuple((1,g,3+2*g) for g in r.sample(range(1,21),8))
            obs=tuple(sum(w[i][k] for i in [1,4,7]) for k in (0,1))
        else:
            w=tuple((r.randint(-3,4),r.randint(-5,6),r.randint(-9,12))
                    for _ in range(r.randrange(5,11)))
            choices=[r.randrange(2) for _ in w]
            obs=tuple(sum(row[k]*i for row,i in zip(w,choices)) for k in (0,1))
            if r.randrange(5)==0:
                obs=(obs[0]+1,obs[1]-2)
        yield w,obs,base


def run():
    begin,cpu=perf_counter(),process_time()
    by={}
    for i,kind in enumerate(('conflict','joint_affine','mixed')):
        out=Counter(cases=0,exact=0,proved=0,ambiguous=0,inconsistent=0,
                    unique_over_marginals=0, conflict_over_marginals=0,
                    marginal_unwarranted_singleton=0,bounded_wrong=0,bounded_unresolved=0)
        for w,obs,b in panel(617713+i*376,kind,240):
            truth=forward(w,obs,b)
            selected=joint(w,obs,base=b)
            bounds=marginals(w,obs,base=b)
            bounded=joint(w,obs,base=b,budget=3,max_branches=19)
            expected='inconsistent' if truth is None else 'proved' if truth[0]==truth[1] else 'ambiguous'
            out['cases'] += 1
            out['exact'] += (selected.status,selected.values)==(expected,truth)
            out[selected.status] += 1
            out['unique_over_marginals'] += selected.status=='proved' and (bounds is None or bounds[0]!=bounds[1])
            out['conflict_over_marginals'] += selected.status=='inconsistent' and bounds is not None
            out['marginal_unwarranted_singleton'] += bounds is not None and bounds[0]==bounds[1] and truth is None
            out['bounded_unresolved'] += bounded.status=='unresolved'
            out['bounded_wrong'] += bounded.status!='unresolved' and (bounded.status,bounded.values)!=(expected,truth)
        by[kind]=dict(out)
    return dict(panels=by,cpu_s=process_time()-cpu,wall_s=perf_counter()-begin,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(m['cases']==m['exact'] and not m['bounded_wrong'] for m in data['panels'].values())
