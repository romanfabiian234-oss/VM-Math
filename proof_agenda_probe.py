"""Direct speed comparison including proof replay and irrelevant rule overhead."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
import zipfile
import numpy as np

from learned_proof import panels,symbolic
from proof_witness import select,replay
from proof_witness_probe import encode
from pronto_horn import Unsupported
from pronto_horn_probe import SHA,REF,SOURCE
from proof_agenda import agenda


def timed(func):
    t=perf_counter()
    r=func()
    return r,perf_counter()-t


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('source mismatch')
    t,cpu=perf_counter(),process_time()
    r=random.Random(791197)
    tests={}
    with np.load(a.weights,allow_pickle=False) as f:
        w=tuple(f[f's7_full_{i}'] for i in range(4))
    for mode in ('chain','noisy','cycle','and-block'):
        res=Counter(cases=0,same=0,agenda_valid=0,neural_valid=0,agenda_wall_s=0.,neural_wall_s=0.,
                    agenda_visits=0,neural_visits=0,truth_reference=0)
        for n,fact,rule in panels(4182919,mode,96):
            goals={r.randrange(n),r.randrange(n)}
            ref=goals<=symbolic(n,fact,rule)
            x,ta=timed(lambda:agenda(fact,rule,goals))
            y,tb=timed(lambda:select(w,n,fact,rule,goals))
            res['cases']+=1
            res['same']+=x.status==y.status and (x.status=='proved')==ref
            res['truth_reference']+=ref
            res['agenda_valid']+=x.status=='proved' and replay(fact,rule,goals,x.ordered_rule_indices)
            res['neural_valid']+=y.status=='proved' and replay(fact,rule,goals,y.ordered_rule_indices)
            res['agenda_wall_s']+=ta
            res['neural_wall_s']+=tb
            res['agenda_visits']+=x.visited
            res['neural_visits']+=y.visited
        tests[mode]=dict(res)
    allp=Counter(rows=0,eligible=0,same=0,agenda_proved=0,neural_proved=0,
                agenda_seconds=0.,neural_seconds=0.,agenda_visits=0,neural_visits=0)
    with zipfile.ZipFile(a.archive) as z:
        for member in sorted(x for x in z.namelist() if x.endswith('.json')):
            for row in json.loads(z.read(member)).values():
                v=row['test_example']
                allp['rows']+=1
                try:
                    n,g,s,q,opp=encode(v['question'],v['query'])
                except Unsupported:
                    continue
                truth=symbolic(n,g,s)
                if any(i in truth and j in truth for i,j in opp):
                    continue
                x,ta=timed(lambda:agenda(g,s,q))
                y,tb=timed(lambda:select(w,n,g,s,q))
                allp['eligible']+=1
                allp['same']+=x.status==y.status
                allp['agenda_proved']+=x.status=='proved'
                allp['neural_proved']+=y.status=='proved'
                allp['agenda_seconds']+=ta
                allp['neural_seconds']+=tb
                allp['agenda_visits']+=x.visited
                allp['neural_visits']+=y.visited
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,self_generated=tests,
                    external=dict(allp),cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                    indent=2,sort_keys=True)+'\n')
    assert allp['eligible']==allp['same']
    assert all(x['cases']==x['same'] for x in tests.values())


if __name__=='__main__':
    main()
