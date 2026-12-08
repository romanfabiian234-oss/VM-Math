"""Count genuine positive/negative answers for a future confidence-only pilot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_constant_planner_external import evaluate,load_checkpoint
from learned_gsm_baseline import read
from train_constant_planner import prepare
from train_numeric_register_feedback import load_arithmetic


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,cpu=perf_counter(),process_time()
    v,_,_,ids=prepare(a.gsm,include_source_ids=True)
    a0=list(ids["enhanced"]["train"])
    source=read(a.gsm,"train")
    choose=sorted(a0,key=lambda j:sha256(f"confidence-only-pilot-scope:{j}".encode()).digest())[:768]
    if set(choose)&set(ids["enhanced"]["held"]):raise ValueError("split construction")
    rows=[source[k] for k in choose]
    ar,div=load_arithmetic(a.arithmetic,a.division)
    out={}
    for p in a.weights:
        model,w,c=load_checkpoint(p)
        if w!=v:raise ValueError("different tokenizer")
        r=evaluate(p,rows,ar,div,loaded=(model,w,c),offline=False,with_indices=True,batch_size=64)
        num=r["counters"]["neural"]
        ok=num.get("correct",0)
        wrong=num.get("finished",0)-ok
        out[str(c["seed"])]=dict(counters=num,answered_wrong=wrong,answered_correct=ok,
             enough_mixed=(ok>=30 and wrong>=30),base_sha256=sha256(p.read_bytes()).hexdigest())
    return dict(source="deterministic GSM8K TRAIN shortlist; not external test or calibration fit",
                rows=len(rows),row_order_sha256=sha256(json.dumps(choose,separators=(",",":")).encode()).hexdigest(),
                results=out,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
