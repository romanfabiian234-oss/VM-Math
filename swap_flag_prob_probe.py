"""Check common causes against forward assignments and an independence control."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from swap_flag_prob import Flag,infer
from swap_probability import distribution


def forward(n,ops,q,p):
    ids=tuple(p)+tuple(i for i,x in enumerate(ops) if not isinstance(x[2],Flag))
    out=defaultdict(Q)
    for flags in product((False,True),repeat=len(ids)):
        m=dict(zip(ids,flags))
        r=list(range(n))
        w=Q(1)
        for key in ids:
            pr=p[key] if isinstance(key,str) else ops[key][2]
            w*=pr if m[key] else 1-pr
        for i,(a,b,key) in enumerate(ops):
            v=m[key.name]==key.positive if isinstance(key,Flag) else m[i]
            if v:
                r[a],r[b]=r[b],r[a]
        if w:
            out[tuple(r[x] for x in q)]+=w
    return dict(out)


def cases(seed,mode,count):
    rng=random.Random(seed)
    for _ in range(count):
        n=rng.randrange(3,9)
        i,j=rng.sample(range(n),2)
        p={'x':rng.choice((Q(1,4),Q(1,2),Q(4,5))), 'y':Q(2,3)}
        if mode=='shared':
            seq=((i,j,Flag('x')),(j,i,Flag('x')))
        elif mode=='opposite':
            seq=((i,j,Flag('x')),(j,i,Flag('x',False)))
        else:
            seq=tuple((*rng.sample(range(n),2),rng.choice(
                (Flag('x'),Flag('y'),Flag('x',False),Flag('y',False),Q(0),Q(1,2),Q(1))))
                for _ in range(rng.randrange(5,10)))
        yield n,seq,(i,j),p


def run():
    t,cpu=perf_counter(),process_time()
    out={}
    for i,mode in enumerate(('shared','opposite','mixed')):
        records=Counter(cases=0,exact=0,independent_wrong=0,capped_wrong=0,capped_unresolved=0,peak=0)
        for n,seq,q,p in cases(9001183+i*287,mode,192):
            a=infer(n,seq,q,p)
            truth=forward(n,seq,q,p)
            base=distribution(n,tuple((i,j,(p[k.name] if k.positive else 1-p[k.name])
                                      if isinstance(k,Flag) else k) for i,j,k in seq),q)
            cap=infer(n,seq,q,p,limit=1)
            records['cases']+=1
            records['exact']+=a.masses==truth and a.status=='exact'
            records['independent_wrong']+=base.masses!=truth
            records['capped_wrong']+=cap.status!='unresolved' and cap.masses!=truth
            records['capped_unresolved']+=cap.status=='unresolved'
            records['peak']=max(records['peak'],a.peak)
        out[mode]=dict(records)
    return dict(panels=out,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(v['cases']==v['exact'] and not v['capped_wrong'] for v in d['panels'].values())
