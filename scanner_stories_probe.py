"""Full-world checks including unsupported evidence and damaged declarations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from scanner_stories import HEADER,QUERY,solve
from sensor_dependence_probe import direct,panels


def run():
    start,cpu=perf_counter(),process_time()
    rng=random.Random(637713)
    out={}
    for i,mode in enumerate(('duplicate','mixed','impossible','unattested','damaged')):
        row=Counter(cases=0,correct=0,exact=0,impossible=0,unsupported=0)
        data='mixed' if mode in ('unattested','damaged') else mode
        for e,y,h,g in panels(981151+i*131,data,144):
            lines=[f'Shipment D{j} brings {a} parcels worth {b} credits if it arrives; probability {p}.'
                   for j,(a,b,p) in enumerate(e)]
            lines.extend(f'Shared error {a} has probability {p}.' for a,p in h.items())
            for j,(r,errors) in enumerate(zip(y,g)):
                lines.append(f'Scanner S{j} reported {r} parcels.')
                lines.extend(f'Scanner S{j} has private error {a} with probability {p}.' for a,p in errors.items())
            if mode=='damaged':
                lines.append('Scanner S0 has private error 99 with probability 1.')
            rng.shuffle(lines)
            header=HEADER if mode!='unattested' else 'The relation between scanner errors is unknown.'
            gold=direct(e,y,h,g)
            if mode in ('unattested','damaged'):
                expected=('unsupported',None,None,None)
            else:
                expected=('exact' if gold[0] else 'impossible',*gold)
            got=solve('\n'.join((header,*lines,QUERY)))
            row['cases']+=1
            row['correct']+=(got.status,got.evidence,got.mean,got.variance)==expected
            row[got.status]+=1
        out[mode]=dict(row)
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['correct'] for x in d['panels'].values())
