"""Exhaustively re-check latent-memory transitions after compact parameter storage."""
import argparse
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch

from latent_swap import Memory,VALUES,episodes
from latent_swap_projection import certificate
from latent_swap_terminal import final_before_projection


def compact(a,mode):
    if mode=="original":return a.copy(),a.nbytes
    if mode=="float16":return a.astype(np.float16).astype(np.float32),2*a.size
    bits=8 if mode=="int8" else 4
    top=(1<<(bits-1))-1
    scale=np.float32(np.max(np.abs(a))/top)
    if not scale:
        return a.copy(),math.ceil(bits*a.size/8)+4
    q=np.clip(np.rint(a/scale),-top,top).astype(np.int8)
    return (q.astype(np.float32)*scale),math.ceil(bits*a.size/8)+4


def run(path):
    start=time.process_time()
    torch.set_num_threads(1)
    panel=episodes(7811161,72,(7,9),(73,191,384))
    out={}
    with np.load(path,allow_pickle=False) as d:
        for seed in (7,23,41):
            for hard in (False,True):
                key=f"s{seed}_{'unchanged_mask' if hard else 'all_slots'}"
                stats={}
                for mode in ("original","float16","int8","int4"):
                    m=Memory(hard)
                    arrays={k:compact(d[key+"_"+k],mode) for k in m.state_dict()}
                    m.load_state_dict({k:torch.from_numpy(a) for k,(a,_) in arrays.items()})
                    m.eval()
                    c=certificate(m)
                    sufficient=c["swap_correct"]==c["swap_total"] and c["untouched_correct"]==VALUES
                    q={"transition":c,"certified_terminal":sufficient,
                       "nominal_parameter_bytes":sum(n for _,n in arrays.values())}
                    if sufficient:
                        q["stress_projection_each"]=final_before_projection(m,panel,1)
                    stats[mode]=q
                out[key]=stats
    return {"models":out,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
