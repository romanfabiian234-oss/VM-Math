"""Fresh end-to-end word problems and unsupported controls."""
from collections import Counter
from itertools import combinations
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from ledger_joint import marginals
from parcel_word import START,END,solve


def txt_w(g,kilos):
    if kilos:
        return f'{g//1000}.{g%1000:03d} kg'
    return f'{g} g'


def example(w,c,marker,i):
    if i==0:
        return f'Parcel {marker} weighs {w} and costs {c} to ship.'
    if i==1:
        return f'Shipping parcel {marker} costs {c}; it weighs {w}.'
    return f'For parcel {marker}, the postage is {c} and the weight is {w}.'


def run():
    t,cpu=perf_counter(),process_time()
    rng=random.Random(7188135)
    panels={}
    for typ in ('same_base_rate','mixed_rates','impossible','unsupported'):
        row=Counter(cases=0,exact=0,proved=0,ambiguous=0,inconsistent=0,unsupported=0,
                    unique_over_separate_clues=0,wrong_assertions=0)
        for e in range(180):
            n=rng.randint(5,10)
            w=tuple(50*rng.randrange(2,36) for _ in range(n))
            # Per-parcel base postage plus a uniform rate, or per-item variation.
            c=tuple(155+k//5 if typ=='same_base_rate' else rng.randrange(50,1201) for k in w)
            count=rng.randint(1,n-1)
            weight=sum(w[j] for j in rng.sample(range(n),count))
            if typ=='impossible':
                weight+=1
            lines=[example(txt_w(g,(j+e)%2),f'${p//100}.{p%100:02d}',f'{chr(65+j)}{e%131}',(j+e)%3)
                   for j,(g,p) in enumerate(zip(w,c))]
            rng.shuffle(lines)
            wstr=txt_w(weight,e%2)
            summary=(f'Exactly {count} parcels shipped, weighing {wstr} together.' if e%2==0 else
                     f'The shipped parcels weighed {wstr} in total; {count} parcels shipped.')
            if typ=='unsupported':
                choice=e%6
                if choice==0: lines.insert(0,lines[0])
                elif choice==1: lines.append('A parcel may have been returned after weighing.')
                elif choice==2: lines[0]=lines[0].replace('$','€')
                elif choice==3: summary=summary.replace(wstr,'0.5 g')
                elif choice==4: lines[0]=lines[0]+' Shipping is not guaranteed.'
                else: summary='Some unknown parcels shipped.'
            outcome=solve('\n'.join([START,*lines,summary,END]))
            row['cases']+=1
            row[outcome.status]+=1
            valid=[sum(c[i] for i in k) for k in combinations(range(n),count) if sum(w[i] for i in k)==weight]
            want=None if typ=='unsupported' or not valid else (min(valid),max(valid))
            status='unsupported' if typ=='unsupported' else 'inconsistent' if not valid else 'proved' if want[0]==want[1] else 'ambiguous'
            row['exact']+=(outcome.status,outcome.cents)==(status,want)
            row['wrong_assertions']+=outcome.status=='proved' and (outcome.status,outcome.cents)!=(status,want)
            if typ!='unsupported':
                apart=marginals(tuple((1,k,p) for k,p in zip(w,c)),(count,weight))
                row['unique_over_separate_clues']+=status=='proved' and (apart is None or apart[0]!=apart[1])
        panels[typ]=dict(row)
    return dict(panels=panels,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['exact']==x['cases'] for x in data['panels'].values())
