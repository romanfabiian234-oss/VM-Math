"""Aggregate only: independently replay viable real second-step TRAIN receipts."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from experiment_queue import atomic
from vm_continuation_transfer_data_v45 import audit_source


def run(a):
    c=process_time()
    results=audit_source(a.source,limit=127)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=results,scope='pinned TRAIN second-operation documentary census',
        cpu_seconds=process_time()-c,
        note='Aggregate only; real first arithmetic coincidences are not controlled story contrasts. No raw data or targets emitted.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
