"""Identical conditional math before/after integer lifting, with bounded stress."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

from conditional_moments import condition
from conditional_moments_int import condition_int
from conditional_moments_probe import independent,panel


def truth(result):
    return result.status,result.evidence,result.mean,result.variance


def run():
    t,cpu=perf_counter(),process_time()
    smoke=Counter(cases=0,equal=0,budget_equal=0)
    for kind in ('ordinary','impossible'):
        for events,obs,base in panel(4171821,kind,144):
            want=independent(events,obs,base)
            result=condition_int(events,obs,base=base)
            x=condition_int(events,obs,base=base,limit=5,max_steps=70)
            smoke['cases']+=1
            smoke['equal']+=truth(result)[1:]==want and truth(result)==truth(condition(events,obs,base=base))
            smoke['budget_equal']+=x.status=='unresolved' or truth(x)[1:]==want
    r=random.Random(141819)
    large=[]
    for k,n in enumerate((48,128,256)):
        e=tuple((1,r.randrange(-80,92),r.choice((Q(1,2),Q(2,7),Q(3,11),Q(5,13),Q(4,9))))
                for _ in range(n))
        obs=n//3
        times={}
        got={}
        for name,fn in (('fraction',condition),('integer',condition_int)):
            sample=[]
            for _ in range(3):
                before=perf_counter()
                got[name]=fn(e,obs)
                sample.append(perf_counter()-before)
            times[name]=median(sample)
        large.append(dict(n=n,obs=obs,equal=truth(got['fraction'])==truth(got['integer']),
                          status=got['integer'].status,seconds=times,peak=got['integer'].peak))
    cap=condition_int(((1,1,Q(1,43)),)*128,60,max_bits=32)
    report=dict(smoke=smoke,scale=large,too_many_denominator_bits_status=cap.status,
                cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert d['smoke']['cases']==d['smoke']['equal']==d['smoke']['budget_equal']
    assert all(x['equal'] and x['status']=='exact' for x in d['scale'])
    assert d['too_many_denominator_bits_status']=='unresolved'
