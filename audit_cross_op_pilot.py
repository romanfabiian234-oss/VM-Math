"""Run the sealed first-action gate for a matched cross-operation training pair."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_stop_attribution import first_departure
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import batch,prepare


@torch.inference_mode()
def predict(net,rows):
    actions=set()
    programs=set()
    stages=Counter()
    for offset in range(0,len(rows),64):
        group=rows[offset:offset+64]
        t,p,m,*_=batch([(t,p,[]) for t,p,_ in group],np.arange(len(group)))
        for i,(program,(_,_,gold)) in enumerate(zip(pack(*net(t,p,m,LIMIT)),group,strict=True)):
            depth,key=first_departure(program,gold)
            if depth>0: actions.add(i+offset)
            if key=="exact_stop": programs.add(i+offset)
            stages[key]+=1
    return actions,programs,stages


def changes(a,b):
    return dict(control=len(a),linked=len(b),gained=len(b-a),lost=len(a-b))


def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    v,_,d,ids=prepare(a.gsm,include_source_ids=True)
    rows=d["enhanced"]["held"]
    cp=[]
    out={}
    for path,arm in zip((a.control,a.linked),("control","linked"),strict=True):
        net,w,c=load_checkpoint(path)
        if w!=v or c.get("cross_op_contrast")!=arm: raise ValueError("incorrect comparison arm")
        cp.append({k:v for k,v in c.items() if k!="cross_op_contrast"})
        p,q,s=predict(net,rows)
        out[arm]=dict(weights_sha256=sha256(path.read_bytes()).hexdigest(),counts=s,
                      first=p,whole=q)
    if cp[0]!=cp[1]: raise ValueError("different checkpoints/data between matched runs")
    x,y=out["control"],out["linked"]
    first=changes(x.pop("first"),y.pop("first"))
    whole=changes(x.pop("whole"),y.pop("whole"))
    return dict(seed=cp[0]["seed"],rows=len(rows),weights=out,first_action=first,complete_plan=whole,
                pass_seed_gate=first["linked"]-first["control"]>=15 and whole["linked"]>=whole["control"],
                held_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","control","linked"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
