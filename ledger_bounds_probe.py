"""Quantify the answer value of an exact observation on a transfer ledger."""
from collections import Counter
from itertools import product
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from ledger_bounds import infer


def brute(pairs,obs,base):
    counts=[base+sum(b*t for (a,b),t in zip(pairs,bits))
            for bits in product((False,True),repeat=len(pairs))
            if sum(a*t for (a,b),t in zip(pairs,bits))==obs]
    return (min(counts),max(counts)) if counts else None


def panels(seed,family,n):
    r=random.Random(seed)
    for _ in range(n):
        base=r.randint(-10,10)
        length=r.randrange(4,11)
        if family=='affine':
            a=tuple(r.randrange(-5,7) for _ in range(length))
            a=a if any(a) else (1,*a[1:])
            k=r.choice((-3,-2,1,2,3))
            pairs=tuple((c,c*k) for c in a)
        elif family=='parity':
            pairs=tuple((2*r.randrange(-4,5),r.randrange(-5,7)) for _ in range(length))
        else:
            pairs=tuple((r.randrange(-5,7),r.randrange(-5,7)) for _ in range(length))
        obs=sum(a for a,_ in pairs if r.randrange(2))+(family=='parity')
        yield pairs,obs,base


def run():
    start,cpu=perf_counter(),process_time()
    out={}
    for i,family in enumerate(('affine','parity','mixed')):
        row=Counter(cases=0, exact=0, proved=0, ambiguous=0, inconsistent=0, independent_proved=0,
                    budget_unresolved=0, budget_wrong=0)
        for pairs,obs,base in panels(7614171+231*i,family,240):
            truth=brute(pairs,obs,base)
            full=infer(pairs,obs,base=base)
            cheap=infer(pairs,obs,base=base,budget=2)
            expected='inconsistent' if truth is None else 'proved' if truth[0]==truth[1] else 'ambiguous'
            row['cases']+=1
            row['exact']+=full.values==truth and full.status==expected
            row[full.status]+=1
            row['independent_proved']+=not any(b for _,b in pairs)
            row['budget_unresolved']+=cheap.status=='unresolved'
            row['budget_wrong']+=cheap.status!='unresolved' and (cheap.status!=expected or cheap.values!=truth)
        out[family]=dict(row)
    n=512
    amounts=tuple((1,3) for _ in range(n))
    t=perf_counter()
    full=infer(amounts,257,base=11)
    target=dict(bits=n,status=full.status,values=full.values,peak=full.peak_states,
                transitions=full.work,wall_s=perf_counter()-t)
    return dict(panels=out,long=target,wall_s=perf_counter()-start,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and x['budget_wrong']==0 for x in data['panels'].values())
    assert data['long']['values']==(782,782)
