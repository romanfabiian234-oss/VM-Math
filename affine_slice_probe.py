"""Full forward worlds for backward execution; preserve coverage limitations."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from affine_slice import Write,evaluate


def oracle(values,actions,query):
    out=set()
    for history in product(*actions):
        v=list(values)
        for a in history:
            v[a.dst]=sum(v[i]*k for i,k in a.terms)+a.const
        out.add(v[query])
    return frozenset(out)


def panel(seed,mode,count):
    rng=random.Random(seed)
    for _ in range(count):
        n=5
        q=rng.randrange(n)
        a,b=rng.sample([i for i in range(n) if i!=q],2)
        initial=tuple(Q(rng.randint(-7,12),rng.randint(1,5)) for _ in range(n))
        known=lambda i: (Write(i,((i,Q(2,3)),),rng.randint(-2,3)),)
        if mode=='dead':
            ops=tuple(known(a) if i%2 else (Write(b,((q,1),)),Write(b,(),8)) for i in range(8))
        elif mode=='overwrites':
            ops=(((Write(q,(),1),Write(q,(),2))),
                 (Write(q,(),rng.randint(1,20)),),
                 known(q))
        elif mode=='cancel':
            # q := a, then q -= a. Unknown early value of a cancels exactly.
            ops=((Write(a,(),1),Write(a,(),5)),
                 (Write(q,((a,1),)),),
                 (Write(q,((q,1),(a,-1)),),))
        elif mode=='address':
            ops=((Write(a,(),1),Write(q,(),20)),)
        else:
            seq=[]
            for _ in range(8):
                dest=rng.randrange(n)
                alts=tuple(Write(dest if j==0 else rng.randrange(n),
                                 tuple((rng.randrange(n),Q(rng.randint(-2,4),rng.randint(1,3)))
                                       for _ in range(rng.randrange(3))),rng.randint(-3,5))
                           for j in range(1+(rng.randrange(3)==0)))
                seq.append(alts)
            ops=tuple(seq)
        yield initial,ops,q


def run():
    wall,cpu=perf_counter(),process_time()
    out={}
    for i,mode in enumerate(('dead','overwrites','cancel','address','mixed')):
        row=Counter(cases=0,exact=0,proved=0,ambiguous=0,strict_proved=0,
                    bounded_unresolved=0,bounded_errors=0,dead_events=0,visits=0)
        for v,ops,q in panel(3183392+i*171,mode,192):
            want=oracle(v,ops,q)
            outp=evaluate(v,ops,q)
            bound=evaluate(v,ops,q,limit=1)
            row['cases']+=1
            row['exact']+=outp.values==want
            row[outp.status]+=1
            row['strict_proved']+=all(len(x)==1 for x in ops) and len(want)==1
            row['bounded_unresolved']+=bound.status=='unresolved'
            row['bounded_errors']+=bound.status!='unresolved' and bound.values!=want
            row['dead_events']+=outp.dead_events
            row['visits']+=outp.visits
        out[mode]=dict(row)
    # Long unrelated stream, then only one trusted overwrite on the query slot.
    n=5000
    seq=((Write(1,((1,1),),1),Write(1,(),13)),)*n+((Write(0,(),24),),)
    started=perf_counter()
    got=evaluate((1,2),seq,0)
    large=dict(n=n+1,visits=got.visits,dead=got.dead_events,value=str(next(iter(got.values))),
               wall_s=perf_counter()-started)
    return dict(panels=out,large=large,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and not x['bounded_errors'] for x in data['panels'].values())
