"""Validate consensus independently, including trivial/nontrivial equal tails."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from conditional_threshold_probe import enumerate_tail
from probability_scope_guard import resolve


def run():
    t,cpu=perf_counter(),process_time()
    rng=random.Random(810673)
    result={}
    for mode in ('nontrivial_agreement','different','one_impossible','unknown_scope'):
        d=Counter(cases=0,exact=0,proved=0,ambiguous=0,unsupported=0,wrong_if_guess_prior=0)
        for i in range(160):
            e=tuple((1,rng.randrange(3,20),rng.choice((Q(1,3),Q(1,2),Q(3,4)))) for _ in range(5))
            threshold=rng.randrange(5,30)
            obs=2
            if mode=='nontrivial_agreement':
                e=tuple((a,0,p) for a,b,p in e)+((0,11,Q(1,3)),)
                threshold=7
            if mode=='one_impossible':
                obs=100
            q='unparsed' if mode=='unknown_scope' else 'both-readings'
            want_c=enumerate_tail(e,obs,threshold,0)[1]
            want_u=enumerate_tail(tuple((0,b,p) for _,b,p in e),0,threshold,0)[1]
            want=None if q=='unparsed' or want_c!=want_u or want_c is None else want_c
            status='unsupported' if q=='unparsed' else 'ambiguous' if want is None else 'proved'
            x=resolve(e,obs,threshold,mode=q)
            d['cases']+=1
            d[x.status]+=1
            d['exact']+=(x.status,x.probability)==(status,want)
            if q!='unparsed':
                d['wrong_if_guess_prior']+=want_u!=want_c
        result[mode]=dict(d)
    return dict(panels=result,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in d['panels'].values())
