"""Frozen transfer check from the unary PrOntoQA Horn parser to official OWA data."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
from pronto_horn import run

SELECTED={
    'depth3':'bec7afffdb4662ce61859acdf397edba12e3ae7bfad1c12ade1629a8bf3b39d6',
    'natlang':'2be19f980e9ccde1ff26e7a0787b61f0c85264a400cad501866df575accade2b',
}


def label(x):
    if type(x) is bool:
        return 'proved' if x else 'refuted'
    if isinstance(x,str) and x.lower()=='unknown':
        return 'unknown'
    raise ValueError('unexpected OWA label')


def run_audit(root,out):
    start,cpu=perf_counter(),process_time()
    panels={}
    for k,checksum in SELECTED.items():
        file=root/f'{k}.jsonl'
        counts=Counter()
        gold=Counter()
        reasons=Counter()
        digest=sha256()
        with file.open('rb') as f:
            for row in f:
                digest.update(row)
                x=json.loads(row)
                counts['theories']+=1
                for v in x['questions'].values():
                    ref=label(v['answer'])
                    gold[ref]+=1
                    a=run(x['theory'],'Prove: '+v['question'])
                    answer='unknown' if a.status=='unresolved' and a.reason.startswith('not derivable') else a.status
                    counts['questions']+=1
                    counts[answer]+=1
                    counts['correct']+=answer==ref
                    if answer in ('unsupported','inconsistent','unresolved'):
                        reasons[a.reason or answer]+=1
        if digest.hexdigest()!=checksum:
            raise ValueError('tested bytes do not match original member')
        panels[k]=dict(sha256=checksum,gold=gold,counts=counts,unsupported_reasons=reasons)
    out.write_text(json.dumps(dict(panels=panels,wall_s=perf_counter()-start,
                    cpu_s=process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                    indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run_audit(a.data,a.out)
