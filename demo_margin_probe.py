"""Proof fragility under correlated copies; independent fault budget sweep."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from demo_margin import evaluate
from demo_operators import OPS,apply
from demo_sources import infer_sources


def sweep(rows,query,dep):
    grouped=[(dep.get(src,src),a,b,z) for src,a,b,z in rows]
    n=len({r[0] for r in grouped})
    feasible=[(k,infer_sources(grouped,query,faults=k)) for k in range(n+1)]
    a,v=next((k,w) for k,w in feasible if w.status!='contradictory')
    if v.status!='proved':
        return a,None,a
    x=next(iter(v.results))
    b=next((k for k,w in feasible[a:] if w.status!='proved' or w.results!={x}),None)
    return a,x,b


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(5517441)
    result={}
    groups={'rumour-a':'rumour-origin','rumour-b':'rumour-origin','rumour-c':'rumour-origin',
            'rumour-d':'rumour-origin'}
    for mode in ('cloned_evidence','genuine_conflict','trusted'):
        s=Counter(cases=0,exact_frontiers=0,naive_wrong=0,grouped_right=0,grouped_wrong=0,
                  grouped_ambiguous=0,naive_ambiguous=0)
        for _ in range(192):
            selected,wrong=r.sample(OPS,2)
            pair=(Q(2),Q(3))
            q=(Q(r.randint(2,9)),Q(r.randint(2,7)))
            target=apply(selected,*q)
            rows=[(f'true-{i}',*pair,apply(selected,*pair)) for i in range(2)]
            if mode!='trusted':
                rows.extend((name,*pair,apply(wrong,*pair)) for name in groups)
            dep=groups if mode=='cloned_evidence' else {}
            a=evaluate(rows,q,dependence=dep)
            b=evaluate(rows,q)
            ref=sweep(rows,q,dep)
            s['cases']+=1
            s['exact_frontiers']+=(a.best_required_faults,a.result,a.first_challenging_faults)==ref
            s['naive_wrong']+=b.result is not None and b.result!=target
            s['grouped_right']+=a.result==target
            s['grouped_wrong']+=a.result is not None and a.result!=target
            s['grouped_ambiguous']+=a.status=='ambiguous'
            s['naive_ambiguous']+=b.status=='ambiguous'
        result[mode]=dict(s)
    return dict(panels=result,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['exact_frontiers']==x['cases'] for x in data['panels'].values())
