"""Compare answer-directed questions to identity-directed and static probes."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from demo_operators import OPS,apply,extract
from demo_question import choose


def simulate(candidates,good,choices,targets,mode):
    pool=tuple(candidates)
    tries=list(choices)
    invoices=0
    for _ in range(3):
        values={targets[k] for k in pool}
        if mode!='identity' and len(values)==1:
            return 'done',invoices,len(pool)>1
        if mode=='identity' and len(pool)==1:
            return 'done',invoices,False
        if mode=='static':
            selected=next((z for z in tries if all(apply(p,*z) is not None for p in pool)),None)
        else:
            selected=choose(pool,tries,targets,objective=mode)
        if selected is None:
            break
        tries.remove(selected)
        oracle=apply(good,*selected)
        pool=tuple(x for x in pool if apply(x,*selected)==oracle)
        invoices+=1
    values={targets[k] for k in pool}
    if mode=='identity' and len(pool)>1 or len(values)!=1:
        return 'unresolved',invoices,False
    return 'done',invoices,len(pool)>1


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(76118718)
    out={}
    for panel in ('equal_target','restricted','crossed','full_choices'):
        metrics={k:Counter(cases=0,done=0,unresolved=0,questions=0,without_full_identity=0)
                 for k in ('answer','identity','static')}
        for i in range(240):
            good=r.choice(OPS)
            if panel in ('equal_target','restricted'):
                good=r.choice(('multiply','divide'))
                candidates=extract(((2,1,2),))
                choices=[(Q(j),Q(1)) for j in (2,3,5,7)]
                x,y=Q(r.randint(3,12)),Q(1 if panel=='equal_target' else 2)
            else:
                # Keep weak examples at low symmetry points so multiple
                # hypotheses typically survive before an information request.
                ex=(Q(1),Q(1))
                candidates=extract(((*ex,apply(good,*ex)),))
                all_options=[tuple(map(Q,z)) for z in product(range(1,5),repeat=2)]
                choices=r.sample(all_options,4) if panel=='crossed' else all_options
                x,y=(Q(r.randint(1,6)),Q(r.randint(1,6)))
            r.shuffle(choices)
            targets={a:apply(a,x,y) for a in candidates}
            for mode,stats in metrics.items():
                st,size,part=simulate(candidates,good,choices,targets,mode)
                stats['cases']+=1
                stats[st]+=1
                stats['questions']+=size
                stats['without_full_identity']+=part
        out[panel]={k:dict(v) for k,v in metrics.items()}
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
