"""Post-hoc, frozen-model shortlist cost diagnostic; not a new validation set."""
import argparse
import json
from pathlib import Path
import time

from experiment_queue import atomic
import train_hotpot_support_pair_v114 as protocol
from audit_hotpot_fresh_support_v115 import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','fresh','queue','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    original=a.out
    rows={}
    c=time.process_time()
    for k in (8,12,16):
        protocol.K=k  # Deliberate perturbation to the frozen protocol's candidate cap only.
        a.out=original.with_name(f'k{k}.json')
        before=time.perf_counter()
        run(a)
        z=json.loads(a.out.read_bytes())
        rows[str(k)]=dict(results=z['results'],max_candidate_pairs=k*(k-1)//2,elapsed_s=time.perf_counter()-before)
    atomic(original,dict(results=rows,scope='post-hoc shortlist diagnostic on the same V115 questions; not tuning evidence',
        cpu_seconds=time.process_time()-c))
