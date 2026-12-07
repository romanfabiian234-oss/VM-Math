"""Independent probability oracle and conditional sampling closed form."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import comb
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from conditional_moments import condition


def independent(events,q,base):
    mass=mean=second=Q(0)
    for version in product((False,True),repeat=len(events)):
        a=0
        y=base
        w=Q(1)
        for (x,z,p),active in zip(events,version):
            if active:
                a+=x
                y+=z
                w*=p
            else:
                w*=1-p
        if a==q:
            mass+=w
            mean+=w*y
            second+=w*y*y
    return (mass,mean/mass,second/mass-(mean/mass)**2) if mass else (Q(0),None,None)


def panel(seed,mode,n):
    r=random.Random(seed)
    for i in range(n):
        p=(Q(0),Q(1),Q(1,5),Q(2,3),Q(3,4))
        data=tuple((r.randrange(-3,7)*(2 if mode=='impossible' else 1),r.randrange(-11,17),r.choice(p))
                   for _ in range(r.randrange(4,10)))
        obs=sum(a for a,_,g in data if g and (g==1 or r.randrange(2)))+(mode=='impossible')
        yield data,obs,r.randrange(-5,19)


def run():
    wall,cpu=perf_counter(),process_time()
    out={}
    for i,mode in enumerate(('ordinary','impossible')):
        row=Counter(cases=0,exact=0,proved=0,impossible=0,cap_unresolved=0,cap_wrong=0)
        for data,obs,base in panel(813299+i*416,mode,192):
            target=independent(data,obs,base)
            found=condition(data,obs,base=base)
            restricted=condition(data,obs,base=base,limit=3,max_steps=50)
            row['cases']+=1
            row['exact']+=(found.evidence,found.mean,found.variance)==target
            row['proved']+=found.status=='exact'
            row['impossible']+=found.status=='impossible'
            row['cap_unresolved']+=restricted.status=='unresolved'
            row['cap_wrong']+=restricted.status!='unresolved' and (restricted.evidence,restricted.mean,restricted.variance)!=target
        out[mode]=dict(row)
    n,k=128,40
    xs=tuple((i*37)%61-32 for i in range(n))
    a=perf_counter()
    large=condition(tuple((1,x,Q(1,2)) for x in xs),k)
    b=perf_counter()
    mm=Q(k*sum(xs),n)
    vv=Q(k*(n-k),n*(n-1))*(sum(i*i for i in xs)-Q(sum(xs)**2,n))
    desired=(Q(comb(n,k),1<<n),mm,vv)
    scale=dict(n=n,k=k,exact=(large.evidence,large.mean,large.variance)==desired,
               evidence=str(large.evidence),mean=str(large.mean),variance=str(large.variance),
               peak=large.peak,transitions=large.transitions,wall_s=b-a)
    return dict(panels=out,scale=scale,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and not x['cap_wrong'] for x in data['panels'].values())
    assert data['scale']['exact']
