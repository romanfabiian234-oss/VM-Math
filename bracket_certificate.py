"""Certify projected bracket updates for bounded integer states, and stress drift."""
import argparse
from fractions import Fraction as Q
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from learned_bracket_state import DELTA,estimate,panel,scores


def cert(w,bound):
    if not 1<=bound<=100000 or len(w)!=4 or not np.isfinite(w).all() or max(abs(w))>1e3:
        raise ValueError("certificate_inputs")
    a,*b=(Q(float(t)) for t in w)
    radius=max(abs((a-1)*state+d-int(target))
               for d,target in zip(b,DELTA,strict=True) for state in (0,bound))
    mag=max(Q(1),*(abs(a)*bound+abs(d) for d in b))
    rounding_guard=Q(4*math.ulp(float(mag)))
    return {"bound":bound,"max_ideal_error":float(radius),
            "float64_guard":float(rounding_guard),
            "safe":radius+rounding_guard<Q(1,2)}


def run(ck):
    start=time.process_time()
    sequences={
        "balanced_deep":panel(154211,64,2200,1800,800),
        "balanced_long":panel(764211,64,3200,120,2000),
        "invalid_deep":panel(89593,64,1900,1500,540,True),
    }
    res={}
    with np.load(ck,allow_pickle=False) as f:
        for seed in (7,23,41):
            w=f[str(seed)]
            res[seed]={"certificate":[cert(w,n) for n in (32,512,4096,16000,60000)],
                "panels":{k:{mode:scores(x,estimate(x,w,mode=="projected")) for mode in ("continuous","projected")}
                          for k,x in sequences.items()}}
    return {"runs":res,"lengths":{k:int(x.shape[1]) for k,x in sequences.items()},
            "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
