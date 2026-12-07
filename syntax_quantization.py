"""Measure certificate survival after compact storage of learned coefficients."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from bracket_certificate import cert
from certified_learned_syntax import build,rank_certificate,score
from learned_syntax import generation
from rank_length_probe import project


def dequant(w,bits):
    cap=(1<<(bits-1))-1
    maxval=np.max(np.abs(w))
    if maxval==0:return w.copy()
    scale=float(np.float32(maxval/cap))
    q=np.clip(np.rint(w/scale),-cap,cap).astype(np.int8)
    return (q.astype(np.float64)*scale).astype(w.dtype)


def run(rank_path,scope_path):
    start=time.process_time()
    panel=generation(831894,240,(7,10,13))
    results={}
    with np.load(rank_path,allow_pickle=False) as ranks,np.load(scope_path,allow_pickle=False) as scopes:
        for seed in (7,23,41):
            rank=ranks[f"s{seed}_scope"]
            scope=scopes[str(seed)]
            modes={"original":(rank,scope),
                   "fp16":(rank.astype(np.float16).astype(np.float32),scope.astype(np.float16).astype(np.float64)),
                   "int8_dequant":(dequant(rank,8),dequant(scope,8)),
                   "int4_dequant":(dequant(rank,4),dequant(scope,4)),
                   "tied_int8_dequant":(dequant(project(rank),8),dequant(scope,8))}
            out={}
            for label,(r,s) in modes.items():
                a,b=rank_certificate(r,110),cert(s,64)
                out[label]={"rank":a,"scope":b,"used_for_certified_prediction":a["safe"] and b["safe"]}
                if a["safe"] and b["safe"]:
                    out[label]["measurement"]=score(panel,lambda text:build(text,r,s))
            results[seed]=out
    return {"models":results,"test_n":len(panel),"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank",type=Path)
    p.add_argument("scope",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.rank,a.scope),sort_keys=True,indent=2)+"\n")
