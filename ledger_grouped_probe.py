"""Compare grouped with per-event inference, including no-compression controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

from ledger_bounds import infer
from ledger_bounds_probe import brute
from ledger_grouped import grouped


def panel(seed,mode,count):
    r=random.Random(seed)
    for _ in range(count):
        n=r.randrange(5,12)
        if mode=='distinct':
            a=r.sample(range(1,43),n)
        elif mode=='repeated':
            a=r.choices((1,2,3),k=n)
        else:
            a=r.choices((0,0,2,4,8),k=n)
        w=tuple((x*r.choice((-1,1)),r.randrange(-22,32)) for x in a)
        target=sum(a for a,_ in w if r.randrange(2))+r.choice((0,0,1,-1))
        yield w,target,r.randrange(-10,10)


def run():
    t,cpu=perf_counter(),process_time()
    out={}
    for i,kind in enumerate(('distinct','repeated','mixed_zero')):
        s=Counter(cases=0, mismatches=0, control_transitions=0, group_transitions=0,
                  control_unresolved=0, group_unresolved=0)
        for w,q,b in panel(459182+i*329,kind,240):
            expected=brute(w,q,b)
            control=infer(w,q,base=b)
            new=grouped(w,q,base=b)
            bounded=grouped(w,q,base=b,budget=4,max_branches=31)
            s['cases']+=1
            s['mismatches']+=new.values!=expected or new.status!=control.status or (
                bounded.status!='unresolved' and bounded.values!=expected)
            s['control_transitions']+=control.work
            s['group_transitions']+=new.work
            s['control_unresolved']+=infer(w,q,base=b,budget=4).status=='unresolved'
            s['group_unresolved']+=bounded.status=='unresolved'
        out[kind]=dict(s)
    big=[]
    rng=random.Random(76172)
    for n in (512,1536,4096):
        w=tuple((1,rng.randrange(-999,1000)) for _ in range(n))
        k=n//3
        vals=sorted(b for _,b in w)
        expected=(sum(vals[:k]),sum(vals[-k:]))
        a=perf_counter()
        new=grouped(w,k,budget=16)
        b=perf_counter()
        control=infer(w,k,budget=16)
        elapsed=perf_counter()-b
        big.append(dict(n=n,group_s=b-a,control_s=elapsed,branch_count=new.work,
                        values=new.values,want=expected,control_status=control.status))
    comparable=[]
    for mode,w in (
        ('one_group',tuple((1,rng.randrange(-30,32)) for _ in range(200))),
        ('three_groups',tuple((i%3+1,rng.randrange(-30,32)) for i in range(120))),
        ('all_distinct',tuple((i+1,rng.randrange(-30,32)) for i in range(32))),
    ):
        q=sum(a for a,_ in w)//3
        records={name:[] for name in ('control','grouped')}
        same=True
        for _ in range(7):
            for name,func in (('control',infer),('grouped',grouped)):
                a=perf_counter()
                res=func(w,q)
                records[name].append(perf_counter()-a)
                if name=='control':
                    truth=res
                else:
                    same &= (res.status,res.values)==(truth.status,truth.values)
        comparable.append(dict(mode=mode,n=len(w),same=same,
                               control_s=median(records['control']),grouped_s=median(records['grouped'])))
    return dict(panels=out,scale=big,comparable=comparable,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert not any(x['mismatches'] for x in data['panels'].values())
    assert all(x['values']==x['want'] for x in data['scale'])
    assert all(x['same'] for x in data['comparable'])
