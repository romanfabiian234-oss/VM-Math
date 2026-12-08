"""Measure matched program-only overhead of evaluating one alternate path."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import encode_examples,propose
from train_constant_planner import batch


def run(a):
    torch.set_num_threads(1)
    net,vocab,cfg=load_checkpoint(a.weights)
    x,_=encode_examples(read(a.gsm,"test")[:135],vocab)
    rows=[r[1] for r in x[:128]]
    def timing(branch):
        start=perf_counter()
        for i in range(0,len(rows),32):
            part=rows[i:i+32]
            if branch:
                propose(net,part)
            else:
                tok,p,m,*_=batch(part,np.arange(len(part)))
                net(tok,p,m,LIMIT)
        return perf_counter()-start
    with torch.inference_mode():
        timing(False)
        timing(True)
        elapsed={k:[] for k in ("greedy","one_branch")}
        for i in range(6):
            for mode in (("greedy","one_branch") if i%2==0 else ("one_branch","greedy")):
                elapsed[mode].append(timing(mode=="one_branch"))
    return dict(seed=cfg["seed"],examples=len(rows),threads=1,details_s=elapsed,
                median_ms_per_example={k:median(v)*1000/len(rows) for k,v in elapsed.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("weights",type=Path)
    print(json.dumps(run(p.parse_args()),indent=2))
