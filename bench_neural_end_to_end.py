"""Time raw-question tokenization, neural planning and neural arithmetic."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
from statistics import median
import time

import numpy as np
import torch

from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from learned_gsm_baseline import read


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    rows=read(a.data,"test")
    chosen=Random(415781).sample(range(len(rows)),80)
    fixed=[dict(question=rows[i]["question"]) for i in chosen]
    models=[load_checkpoint(w) for w in a.weights]
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic model")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    for path,m in zip(a.weights,models,strict=True):
        evaluate(path,fixed[:4],core,division,offline=False,loaded=m,batch_size=a.batch)
    elapsed=[[] for _ in models]
    cpu=[[] for _ in models]
    outputs=[None]*len(models)
    for rep in range(4):
        for k in range(len(models)):
            j=(rep+k)%len(models)
            w=a.weights[j]
            start=time.perf_counter()
            c=time.process_time()
            s=evaluate(w,fixed,core,division,offline=False,loaded=models[j],batch_size=a.batch)
            cpu[j].append(time.process_time()-c)
            elapsed[j].append(time.perf_counter()-start)
            if outputs[j] is not None and outputs[j]!=s["counters"]["neural"]:
                raise ValueError("unstable answer completion counters")
            outputs[j]=s["counters"]["neural"]
    return dict(operation="warm end-to-end raw text, neural only, no gold answers; one cold arithmetic cache per repeat",
                questions=len(fixed),sample_seed=415781,batch=a.batch,threads=a.threads,repeats=4,
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                models=[dict(cfg=m[-1],weight_sha256=sha256(w.read_bytes()).hexdigest(),
                             median_ms_per_question=1000*median(x)/len(fixed),
                             wall_seconds=x,cpu_seconds=c,completion=y)
                        for w,m,x,c,y in zip(a.weights,models,elapsed,cpu,outputs,strict=True)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--batch",type=int,choices=(1,40),default=1)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
