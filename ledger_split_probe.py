"""A bounded alternate exact algorithm when grouped search is sparse."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from ledger_joint import joint
from ledger_joint_probe import forward,panel
from ledger_split import split_exact


def run():
    start,cpu=perf_counter(),process_time()
    rng=random.Random(290174)
    out={}
    for i,kind in enumerate(('conflict','joint_affine','mixed')):
        val=Counter(cases=0,exact=0,wrong_limited=0)
        for w,q,b in panel(193139+i*911,kind,160):
            gold=forward(w,q,b)
            r=split_exact(w,q,base=b)
            bounded=split_exact(w,q,base=b,state_limit=3)
            expected='inconsistent' if gold is None else 'proved' if gold[0]==gold[1] else 'ambiguous'
            val['cases']+=1
            val['exact']+=(r.status,r.values)==(expected,gold)
            val['wrong_limited']+=bounded.status!='unresolved' and bounded.values!=gold
        out[kind]=dict(val)
    trials={}
    for mode in ('sparse_large','dense_large','too_many_items'):
        record=Counter(cases=0, matches=0, grouped_resolved=0, split_resolved=0, grouped_work=0,split_work=0)
        split_t=grouped_t=0.
        for i in range(18):
            n=50 if mode=='too_many_items' else 22
            if mode=='sparse_large':
                # Unique target certificate: base-2 contributions encode membership.
                labels=list(range(n))
                rng.shuffle(labels)
                w=tuple((1<<j,rng.randrange(0,1_000_000),rng.randrange(-80,90)) for j in labels)
            else:
                w=tuple((1,1,rng.randrange(-80,90)) for _ in range(n))
            chosen=rng.sample(range(n),n//3)
            q=tuple(sum(w[i][j] for i in chosen) for j in (0,1))
            if mode=='sparse_large':
                answer=sum(w[i][2] for i in chosen)
                expected=(answer,answer)
            else:
                vals=sorted(c for _,_,c in w)
                expected=(sum(vals[:len(chosen)]),sum(vals[-len(chosen):]))
            t=perf_counter()
            split=split_exact(w,q)
            split_t+=perf_counter()-t
            t=perf_counter()
            grouped=joint(w,q,budget=4096)
            grouped_t+=perf_counter()-t
            record['cases']+=1
            record['matches']+=all(x.status=='unresolved' or x.values==expected for x in (split,grouped))
            record['grouped_resolved']+=grouped.status!='unresolved'
            record['split_resolved']+=split.status!='unresolved'
            record['grouped_work']+=grouped.work
            record['split_work']+=split.work
        trials[mode]=dict(record)|dict(split_s=split_t,grouped_s=grouped_t)
    return dict(panels=out,scale=trials,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and not x['wrong_limited'] for x in data['panels'].values())
    assert all(x['cases']==x['matches'] for x in data['scale'].values())
