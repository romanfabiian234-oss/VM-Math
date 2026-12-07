"""Stress a diagnosed sparse prune failure; independent full enumeration oracle."""
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np

from ledger_joint import joint
from ledger_split import split_exact


def oracle(rows,target):
    # Independent forward materialization with all possibilities, int64 bounds
    # are guaranteed by this harness limited to 22 controlled coefficients.
    x=y=z=np.zeros(1,dtype=np.int64)
    for a,b,c in rows:
        x=np.concatenate((x,x+a))
        y=np.concatenate((y,y+b))
        z=np.concatenate((z,z+c))
    values=z[(x==target[0]) & (y==target[1])]
    return (int(values.min()),int(values.max())) if len(values) else None


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(98114651)
    out=[]
    for case in range(8):
        n=20+2*(case%2)
        w=tuple((100_000+r.randrange(10_000),100_000+r.randrange(10_000),r.randint(-90,190))
                for _ in range(n))
        chosen=r.sample(range(n),n//2)
        obs=tuple(sum(w[i][j] for i in chosen) for j in (0,1))
        if case in (2,5,7):
            obs=(obs[0],obs[1]+1)
        a=perf_counter()
        reference=oracle(w,obs)
        b=perf_counter()
        existing=joint(w,obs)
        c=perf_counter()
        new=split_exact(w,obs)
        d=perf_counter()
        out.append(dict(events=n,oracle=reference,split_values=new.values,split_status=new.status,
                        grouped_status=existing.status,grouped_values=existing.values,
                        split_states=new.peak_states,grouped_states=existing.peak_states,
                        oracle_s=b-a,grouped_s=c-b,split_s=d-c))
    return dict(cases=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['split_values']==x['oracle'] and x['split_status']!='unresolved' for x in data['cases'])
    assert all(x['grouped_status']=='unresolved' or x['grouped_values']==x['oracle'] for x in data['cases'])
