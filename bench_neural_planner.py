"""Interleaved planner latency on identical tokenized official questions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import statistics
import time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_gsm_baseline import Q,UNK,read,tokens
from learned_trace_planner import LIMIT, MENTIONS, WORDS
from neural_trace_corpus import mentions
from train_constant_planner import batch


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    models=[load_checkpoint(p) for p in a.weights]
    _,lex,_=models[0]
    if any(v!=lex or c["arm"]!="enhanced" for _,v,c in models):
        raise ValueError("planner timing requires identical vocabulary and input rules")
    dictionary={w:i for i,w in enumerate(lex)}
    fixed=[]
    for r in read(a.data,"test"):
        text=r["question"]
        spans=mentions(text,words=True)
        ids=[Q,*[dictionary.get(w,UNK) for w in tokens(text)]]
        if not 1<=len(spans)<=MENTIONS or len(ids)>WORDS:
            continue
        ix=[1+len(tokens(text[:lo])) for (lo,_),_ in spans]
        if max(ix)<len(ids):
            fixed.append((ids,ix,[]))
        if len(fixed)>=240:
            break
    if len(fixed)!=240:
        raise ValueError("timing panel not available")
    prepared=[batch(fixed,np.arange(i,i+24))[:3] for i in range(0,240,24)]
    for m,_,_ in models:
        m(*prepared[0],LIMIT)
    elapsed=[[] for _ in models]
    for run in range(5):
        for k in range(len(models)):
            j=(k+run)%len(models)
            model,_,_=models[j]
            t=time.perf_counter()
            for block in prepared:
                model(*block,LIMIT)
            elapsed[j].append(time.perf_counter()-t)
    return dict(rows=240, planner_batches=10, batch_size=24, forced_unroll_steps=LIMIT,
                repeats=5,threads=2,operation="planner forward only, no tokenization or arithmetic",
                process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                models=[dict(sha256=sha256(p.read_bytes()).hexdigest(),architecture=cfg.get("triplets",cfg.get("joint_operands",cfg.get("attention_passes","gru"))),
                           runs_seconds=x,median_milliseconds_per_question=1000*statistics.median(x)/240)
                        for p,(_,_,cfg),x in zip(a.weights,models,elapsed,strict=True)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2))
