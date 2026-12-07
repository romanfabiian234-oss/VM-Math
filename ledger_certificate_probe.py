"""Acceptance, unresolved cases, and computational savings on new ledgers."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from ledger_bounds import infer
from ledger_bounds_probe import brute
from ledger_certificate import certified


def panel(seed, mode, count):
    rng=random.Random(seed)
    for _ in range(count):
        g=rng.randint(1,7)
        scale=rng.choice((-5,-2,0,1,4))
        b=rng.randint(-13,19)
        if mode=='dense':
            pool=[1,2,2]+[rng.randint(1,6) for _ in range(7)]
        elif mode=='sparse':
            pool=[1,6,11,19,31,49,79,128]
        else:
            pool=[3,5,7,13,17,20,41,75]
        a=tuple(g*x*rng.choice((-1,1)) for x in pool)
        coeffs=tuple((c,c*scale) if mode != 'general' else (c,rng.randint(-7,7)) for c in a)
        h=sum(c for c,_ in coeffs if rng.randrange(2))
        if mode=='sparse':
            h+=g*rng.randint(-4,4)  # reachable and unreachable inside coarse bounds
        if mode=='off-grid':
            coeffs=tuple((2*c,v) for c,v in coeffs)
            h=h*2+1
        yield coeffs,h,b


def run():
    started,cpu=perf_counter(),process_time()
    out={}
    for i,p in enumerate(('dense','sparse','off-grid','general')):
        row=Counter(cases=0,unexpected=0,naive_budget_unresolved=0,cert_budget_unresolved=0,
                    reference_branch_work=0,cert_branch_work=0)
        for pairs,obs,base in panel(5991358+i*459,p,192):
            truth=brute(pairs,obs,base)
            full=certified(pairs,obs,base=base)
            bounded=certified(pairs,obs,base=base,budget=8)
            naive=infer(pairs,obs,base=base,budget=8)
            complete=infer(pairs,obs,base=base)
            row['cases']+=1
            expected='inconsistent' if truth is None else 'proved' if truth[0]==truth[1] else 'ambiguous'
            row['unexpected']+=(full.result.status!=expected or full.result.values!=truth or
                               (bounded.result.status!='unresolved' and
                               (bounded.result.status!=expected or bounded.result.values!=truth)))
            row['path:'+full.path]+=1
            row['naive_budget_unresolved']+=naive.status=='unresolved'
            row['cert_budget_unresolved']+=bounded.result.status=='unresolved'
            row['reference_branch_work']+=complete.work
            row['cert_branch_work']+=full.result.work
        out[p]=dict(row)
    perf=[]
    for n in (256,512,1536):
        pairs=((1,3),)*n
        start=perf_counter()
        result=certified(pairs,n//2,base=17,budget=16)
        cert_time=perf_counter()-start
        start=perf_counter()
        control=infer(pairs,n//2,base=17,budget=16)
        control_time=perf_counter()-start
        perf.append(dict(n=n,cert_time_s=cert_time,bounded_dp_time_s=control_time,
                         cert_path=result.path,cert_status=result.result.status,
                         bounded_dp_status=control.status,value=result.result.values))
    return dict(panels=out,scale=perf,cpu_s=process_time()-cpu,wall_s=perf_counter()-started,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert not any(x['unexpected'] for x in data['panels'].values())
    assert all(x['cert_status']=='proved' and x['bounded_dp_status']=='unresolved' for x in data['scale'])
