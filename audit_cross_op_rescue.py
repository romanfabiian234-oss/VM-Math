"""Offline one-head oracle attribution; ordinary forward never sees the reference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_stop_attribution import first_departure
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import batch,prepare


def interventions(logits,planes,op,ls,rs):
    if logits.argmax()==4:
        raise ValueError("STOP cases excluded from head interventions")
    n=planes.shape[-1]
    a=torch.zeros((n,n),dtype=torch.bool)
    a[torch.tensor(ls)[:,None],torch.tensor(rs)[None,:]]=True
    if op in (0,2):
        a=a|a.T
    flat=planes.flatten(1)
    pair_under_op=int(flat[op].argmax())
    valid=flat>-9000
    allowed=a.flatten()&valid[op]
    if not bool(allowed.any()):
        raise ValueError("reference pair is not visible")
    # Relative-to-best same-op score exactly preserves the ordinary
    # hierarchical choice if all pairs are available for the same operation.
    rel=flat-flat.amax(-1,keepdim=True)
    restricted=(logits[:4]+rel.masked_fill(~(allowed&valid),-1e8).amax(-1))
    pair_only=bool(restricted.argmax()==op)
    return bool(allowed[pair_under_op]),pair_only


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    words,_,data,ids=prepare(a.gsm,include_source_ids=True)
    held=data["enhanced"]["held"]
    out=[]
    for file in a.weights:
        net,v,cfg=load_checkpoint(file)
        if v[:len(words)]!=words: raise ValueError("unexpected vocabulary")
        totals=Counter()
        depth={k:Counter() for k in ("first","later")}
        for lo in range(0,len(held),48):
            rows=held[lo:lo+48]
            x,p,m,*_=batch([(t,h,[]) for t,h,_ in rows],np.arange(len(rows)))
            o,l,r,cube=net(x,p,m,LIMIT,with_cube=True)
            for k,(trace,(_,_,gold)) in enumerate(zip(pack(o,l,r),rows,strict=True)):
                i,why=first_departure(trace,gold)
                totals[why]+=1
                if why not in ("wrong_operator","wrong_operands"): continue
                count=depth["first" if i==0 else "later"]
                count[why]+=1
                v,ll,rr=gold[i]
                good_op,good_pair=interventions(o[k,i],cube[k,i],v,ll,rr)
                count[f"{why}_correct_if_operation_fixed"]+=int(good_op)
                count[f"{why}_correct_if_pointers_fixed"]+=int(good_pair)
        out.append(dict(seed=cfg["seed"],weights=file.name,weights_sha256=sha256(file.read_bytes()).hexdigest(),
                        totals=totals,errors=dict(depth)))
    return dict(results=out,rows=len(held),
                held_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",nargs="+",type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
