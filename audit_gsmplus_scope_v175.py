"""Same V174 gate on full-source seeds not included in the mini census."""
from argparse import ArgumentParser
from pathlib import Path

from audit_gsmplus_scope_v174 import MINIMUM, PLUS_SHA, census, read
from experiment_queue import atomic

FULL_SHA='885c279bfa9cde767ea23f79fd462d566fa0dbf6af9f2dcf30c75aa94f3d4041'

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--mini',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True,choices=(1,))
    a=p.parse_args()
    ex={r['seed_question'] for r in read(a.mini,PLUS_SHA,2400)}
    r=census(a.source,FULL_SHA,10552,ex)
    r['excluded_mini_seed_count']=len(ex)
    r['deduplication']='Every mini seed excluded across all perturbation families; not source-independent.'
    r['next_action']='frozen evaluation may be designed' if r['evaluate_eligible'] else 'stop; no model evaluation under this gate'
    assert r['minimum_unique_pairs_per_family']==MINIMUM and len(ex)>0
    atomic(a.out,r)
