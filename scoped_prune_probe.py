"""Remove irrelevant glossary choices without hiding an invalid program."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from scoped_operations import solve
from scoped_operations_probe import panel


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(4188971)
    out={}
    for mode in ('other_slots','obsolete','live','zero_error','control'):
        counters=Counter(cases=0,proved=0,ambiguous=0,unresolved=0,contradiction=0,
                         exact=0,naive_unresolved=0,world_visits=0)
        for i in range(192):
            init={'Ada':Q(r.randrange(1,30)),'Belle':Q(r.randrange(1,30))}
            k=Q(r.randrange(1,80))
            moves=tuple(f'Apply alias{j} to {"Belle" if mode=="other_slots" else "Ada"} with 5.'
                        for j in range(48))
            target='Ada'
            if mode=='other_slots':
                events=moves
                expected=('proved',{init['Ada']})
            elif mode=='obsolete':
                events=moves+('From now on, current means set.',f'Apply current to Ada with {k}.')
                expected=('proved',{k})
            elif mode=='zero_error':
                events=moves+('Apply newcomer to Belle with 0.',)
                expected=('unresolved',set())
            elif mode=='live':
                events=moves
                expected=('unresolved',set())
            else:
                p=('current','late','same','irrelevant')[i%4]
                init,events,target,gold,_=next(panel(819013+i,p,1))
                expected=('proved' if len(gold)==1 else 'ambiguous',gold)
            baseline=solve(init,events,target)
            candidate=solve(init,events,target,prune=True)
            counters['cases']+=1
            counters[candidate.status]+=1
            counters['naive_unresolved']+=baseline.status=='unresolved'
            counters['world_visits']+=candidate.choices
            counters['exact']+=(candidate.status,candidate.values)==expected
        out[mode]=dict(counters)
    return dict(panels=out,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in data['panels'].values())
