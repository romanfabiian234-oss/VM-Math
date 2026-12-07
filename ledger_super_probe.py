"""Compare a mathematical subset certificate on untouched structured families."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from ledger_joint_probe import forward
from ledger_superincreasing import greedy_certificate


def make(r,mode,n):
    first=[]
    span=0
    for i in range(n):
        x=span+r.randint(1,6)
        first.append(x)
        span+=x
    second=[r.randint(-60,80) for _ in range(n)]
    if mode=='inapplicable':
        first[-1]=first[-2]
        second[-1]=second[-2]
    axis=r.randrange(2)
    rows=[(a*r.choice((-1,1)),b,r.randrange(-12,20)) if not axis else
          (b,a*r.choice((-1,1)),r.randrange(-12,20)) for a,b in zip(first,second)]
    r.shuffle(rows)
    mask=[r.randrange(2) for _ in rows]
    obs=tuple(sum(row[j] for row,m in zip(rows,mask) if m) for j in (0,1))
    target=sum(row[2] for row,m in zip(rows,mask) if m)
    if mode=='mismatch':
        obs=tuple(q+(i!=axis) for i,q in enumerate(obs))
        target=None
    return tuple(rows),obs,target


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(4107623)
    data={}
    for mode in ('signed','mismatch','inapplicable'):
        bucket=Counter(cases=0,proved=0,inconsistent=0,fallback=0,incorrect=0)
        for _ in range(192):
            w,obs,value=make(r,mode,r.randrange(5,11))
            got=greedy_certificate(w,obs)
            truth=forward(w,obs,0)
            bucket['cases']+=1
            key=got.result.status if got.result is not None else 'fallback'
            bucket[key]+=1
            if got.result is not None:
                bucket['incorrect']+=got.result.values!=truth
        data[mode]=dict(bucket)
    big=[]
    for n in (40,80,256,1024):
        w,obs,value=make(r,'signed',n)
        t0=perf_counter()
        p=greedy_certificate(w,obs)
        big.append(dict(n=n,status=p.result.status,exact=p.result.values==(value,value),
                        axis=p.path,wall_s=perf_counter()-t0))
    return dict(panels=data,scale=big,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=run()
    args.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['incorrect']==0 for x in data['panels'].values())
    assert all(x['exact'] for x in data['scale'])
