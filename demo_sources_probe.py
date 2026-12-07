"""Compare source-budget inference with row voting on replicated witnesses."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from demo_operators import OPS,apply
from demo_sources import infer_sources


def independent(rows,allowed):
    ids=sorted({r[0] for r in rows})
    result=set()
    for n in range(min(len(ids),allowed)+1):
        for omitted in combinations(ids,n):
            remaining=[(Q(x),Q(y),Q(z)) for a,x,y,z in rows if a not in omitted]
            result.update(op for op in OPS if all(apply(op,x,y)==z for x,y,z in remaining))
    return result


def score(rows,query,correct,cap):
    src=infer_sources(rows,query,faults=cap)
    premise=independent(rows,cap)
    if set(src.hypotheses)!=premise:
        raise AssertionError('source deletion reference mismatch')
    vote=sorted(OPS,key=lambda k:sum(apply(k,x,y)==z for _,x,y,z in rows),reverse=True)[0]
    value=apply(vote,*query)
    return src,value==correct


def panel(seed,mode,count):
    r=random.Random(seed)
    for i in range(count):
        op,bad=r.sample(OPS,2)
        valid=[(Q(x),Q(y)) for x,y in ((2,3),(4,7),(5,2),(3,8)) if apply(op,Q(x),Q(y))!=apply(bad,Q(x),Q(y))]
        if mode=='redundant':
            ok_sources,bad_sources=3,1
        elif mode=='weak':
            ok_sources,bad_sources=1,1
        elif mode=='violated':
            ok_sources,bad_sources=1,2
        else:
            ok_sources,bad_sources=3,0
        x,y=valid[0]
        q=(Q(r.randint(2,9)),Q(r.randint(2,10)))
        rows=[]
        for j in range(ok_sources):
            pair=valid[j%len(valid)] if mode=='independent' else (x,y)
            rows.append((f'confirmed-{j}',*pair,apply(op,*pair)))
        for j in range(bad_sources):
            for copies in range(25):
                rows.append((f'noisy-{j}',x,y,apply(bad,x,y)))
        yield rows,q,apply(op,*q)


def run():
    t,cpu=perf_counter(),process_time()
    out={}
    for i,mode in enumerate(('redundant','weak','violated','independent')):
        s=Counter(cases=0,proved_right=0,proved_wrong=0,ambiguous=0,unresolved=0,contradictory=0,
                  strict_proofs=0,vote_right=0,vote_wrong=0)
        for rows,query,target in panel(719241+i*231,mode,192):
            evidence,vote=score(rows,query,target,1)
            s['cases']+=1
            if evidence.status=='proved':
                s['proved_right' if evidence.results=={target} else 'proved_wrong']+=1
            else:s[evidence.status]+=1
            s['vote_right' if vote else 'vote_wrong']+=1
            s['strict_proofs']+=infer_sources(rows,query,faults=0).status=='proved'
        out[mode]=dict(s)
    return dict(panels=out,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert not any(data['panels'][k]['proved_wrong'] for k in ('redundant','weak','independent'))
    assert data['panels']['violated']['proved_wrong']>0
