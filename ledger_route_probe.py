"""End-to-end timing and accuracy audit across unseen solver families."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

from ledger_route import solve
from ledger_joint_probe import forward


def sample(r,mode,n):
    total=0
    w=[]
    aa=[(r.randrange(2,20),r.randrange(2,20)) for _ in range(4)]
    for i in range(n):
        if mode in ('identified','wrong_checksum'):
            a=total+r.randrange(1,4)
            total+=a
            b=r.randrange(1000,9000)
            w.append((b,a*r.choice((-1,1)),r.randrange(-20,80)))
        elif mode=='crowded_end':
            w.append((r.randrange(400_000,410_000),r.randrange(400_000,420_000),r.randrange(-20,80)))
        elif mode in ('dense_mixed','dense_short'):
            a,b=r.choice(aa)
            w.append((a,b,r.randrange(-20,80)))
        elif mode=='gcd_block':
            a=2*r.randrange(1,300)
            b=2*r.randrange(1,600)+a
            w.append((a,b,r.randrange(-20,80)))
        else:
            w.append((r.randrange(-12,20),r.randrange(-26,19),r.randrange(-20,80)))
    choices=r.sample(w,n//2)
    u,v,z=map(sum,zip(*choices))
    if mode=='wrong_checksum':u+=1
    if mode=='gcd_block':v+=1
    return tuple(w),(u,v),z


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(781450206)
    metrics={}
    constrained={'identified','wrong_checksum','gcd_block','small'}
    for mode in ('identified','wrong_checksum','gcd_block','crowded_end','dense_mixed','dense_short','small'):
        records={k:Counter(cases=0,solved=0,wrong=0,matches_reference=0,elapsed_s=0.)
                for k in ('grouped','split','adaptive','same_cert_grouped','same_cert_split')}
        routes=Counter()
        reference_count=0
        for _ in range(30):
            n=r.randint(16,22) if mode not in ('small','dense_mixed') else r.randint(5,10) if mode=='small' else 35
            rows,obs,planted=sample(r,mode,n)
            expected=(planted,planted) if mode=='identified' else forward(rows,obs,0) if mode=='small' else None
            reference_count+=mode in constrained
            got={}
            times={k:[] for k in records}
            for _ in range(5):
                order=list(records)
                r.shuffle(order)
                for k in order:
                    first=k.removeprefix('same_cert_')
                    t0=perf_counter()
                    got[k]=solve(rows,obs,first=first,certificates=k.startswith('same_cert') or k=='adaptive')
                    times[k].append(perf_counter()-t0)
            answers={(q.result.status,q.result.values) for q in got.values() if q.result.status!='unresolved'}
            if len(answers)>1:
                raise AssertionError("certified solvers disagreed")
            a=got['adaptive']
            routes['+'.join(a.stages)]+=1
            for k,item in got.items():
                result=item.result
                records[k]['cases']+=1
                records[k]['elapsed_s']+=median(times[k])
                records[k]['solved']+=result.status!='unresolved'
                if mode in constrained and result.status!='unresolved':
                    correct=result.values==expected
                    records[k]['wrong']+=not correct
                    records[k]['matches_reference']+=correct
        metrics[mode]=dict(routes=routes,reference_cases=reference_count,
                           versions={k:dict(x) for k,x in records.items()})
    return dict(families=metrics,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert not any(x['wrong'] for f in data['families'].values() for x in f['versions'].values())
