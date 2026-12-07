"""Full-world comparison; task dependence is an explicit input, not inferred."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from conditional_threshold import chance
from delivery_probability import HEADER,solve


def oracle(groups,obs,threshold):
    u=v=Q(0)
    for selected in product((False,True),repeat=len(groups)):
        n,z,w=0,0,Q(1)
        for (p,items),k in zip(groups,selected):
            if k:
                n+=len(items)
                z+=sum(items)
                w*=p
            else:
                w*=1-p
        if n==obs:
            u+=w
            v+=w*(z>=threshold)
    return u,v/u if u else None


def cash(cents):
    return f'{cents//100}.{cents%100:02d}'


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(85119139)
    result={}
    for mode in ('together','all_independent','odd_count','unlicensed'):
        row=Counter(cases=0,exact=0,probability=0,impossible=0,unsupported=0,
                    split_wrong=0,split_wrong_when_solved=0)
        for _ in range(180):
            groups=tuple((r.choice((Q(1,2),Q(1,3),Q(3,4),Q(3,7))),
                 tuple(r.randrange(130,1850) for _ in range(1 if mode=='all_independent' else
                                                           2 if mode=='odd_count' else r.randrange(1,4))))
                         for _ in range(r.randrange(3,8)))
            obs=sum(len(v) for _,v in r.sample(groups,r.randrange(1,len(groups))))+(mode=='odd_count')
            threshold=r.randrange(500,9800)
            lines=[]
            i=0
            for j,(p,values) in enumerate(groups):
                lines.append(f'Group G{j} arrives with probability {p}.')
                for v in values:
                    lines.append(f'Parcel P{i} belongs to group G{j} and is worth ${cash(v)}.')
                    i+=1
            r.shuffle(lines)
            intro=HEADER if mode!='unlicensed' else "The same driver may influence several groups."
            text='\n'.join((intro,*lines,f'Record: exactly {obs} parcels arrived.',
                            f'What is the chance the arrived parcels are worth at least ${cash(threshold)}?'))
            got=solve(text)
            want=oracle(groups,obs,threshold) if mode!='unlicensed' else (None,None)
            status='unsupported' if mode=='unlicensed' else 'impossible' if not want[0] else 'exact'
            row['cases']+=1
            row['exact']+=(got.status,got.evidence,got.tail)==(status,*want)
            row['probability' if got.status=='exact' else got.status]+=1
            if mode!='unlicensed':
                mistaken=chance(tuple((1,k,p) for p,parcel in groups for k in parcel),obs,threshold)
                row['split_wrong']+=(mistaken.evidence,mistaken.tail)!=want
                row['split_wrong_when_solved']+=want[1] is not None and mistaken.tail!=want[1]
        result[mode]=dict(row)
    return dict(panels=result,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    assert all(x['cases']==x['exact'] for x in d['panels'].values())
