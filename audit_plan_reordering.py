"""Independent topological-reorder coverage on GSM8K structural training only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from learned_plan_reordering import alternative
from train_constant_planner import prepare

MIN_TRAIN=150


def run(gsm):
    start=perf_counter()
    _,_,d,i=prepare(gsm,include_source_ids=True)
    r=d["enhanced"]["train"]
    ids=i["enhanced"]["train"]
    assert not set(ids)&set(i["enhanced"]["held"])
    has=[];counts=Counter()
    for j,(_,_,steps) in enumerate(r):
        alt=alternative(steps)
        if alt is not None:
            has.append((ids[j],alt))
            counts[len(steps)]+=1
    return dict(train_rows=len(r),accepted_rows=len(has),by_action_count=sorted(counts.items()),
                threshold=MIN_TRAIN,gate=len(has)>=MIN_TRAIN,
                topology_sha256=sha256(json.dumps(has,separators=(",",":")).encode()).hexdigest(),
                train_sha256=sha256((gsm/"train.jsonl").read_bytes()).hexdigest(),
                seconds=perf_counter()-start,note="No test rows or model outputs used.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    print(json.dumps(run(a.gsm),indent=2,sort_keys=True))
