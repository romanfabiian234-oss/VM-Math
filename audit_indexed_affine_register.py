"""Check equivalent hard decoding and measure same-batch CPU latency."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import numpy as np
import torch

from audit_affine_register_transfer import load
from audit_quantized_affine_register import restore
from fit_affine_readout import domain
from train_neural_affine_register import sample


def pred(net,inputs,arm,count):
    return torch.cat([net(*(z[i:i+count] for z in inputs),arm).argmax(-1) for i in range(0,len(inputs[0]),count)])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    tic,cpu=perf_counter(),process_time()
    inputs,y=domain()
    nets={}
    fp,conf=load(a.base)
    tag=sha256(a.base.read_bytes()).hexdigest()
    nets["fp32"]=fp
    nets["int8"]=restore(a.int8,tag)[0]
    new,programs=sample(512,128,np.random.default_rng(83447),"long",modulus=31)
    xs=new[:3]
    gold=new[3]
    measures={}
    for kind,n in nets.items():
        wanted=pred(n,inputs,"hard",128)
        mids=[]
        for arm in ("hard","hard-indexed"):
            for b in (1,17,128):
                r=pred(n,inputs,arm,b)
                mids.append(dict(arm=arm,batch=b,correct=int(r.flatten().eq(y).sum()),
                                 differences=int(r.ne(wanted).sum()),sha256=sha256(r.numpy().tobytes()).hexdigest()))
        history={"hard":[],"hard-indexed":[]}
        traces={}
        for i in range(9):
            order=("hard","hard-indexed") if i%2==0 else ("hard-indexed","hard")
            for arm in order:
                t=perf_counter()
                r=pred(n,xs,arm,128)
                d=perf_counter()-t
                if i>=2:history[arm].append(d)
                if arm in traces and not torch.equal(r,traces[arm]):
                    raise ValueError("runtime route changed within repeats")
                traces[arm]=r
        p,q=(traces[k].eq(gold) for k in history)
        measures[kind]=dict(primitive_by_batch=mids,path_step_differences=int(traces["hard"].ne(traces["hard-indexed"]).sum()),
            exact_full_paths=dict(hard=int(p.all(1).sum()),indexed=int(q.all(1).sum())),timings=history,
            median_seconds={k:median(v) for k,v in history.items()},speed_ratio=median(history["hard"])/median(history["hard-indexed"]))
    return dict(seed=conf["seed"],threads=a.threads,inputs_sha256=sha256(json.dumps(programs,separators=(",",":")).encode()).hexdigest(),
        results=measures,wall_seconds=perf_counter()-tic,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--int8",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
