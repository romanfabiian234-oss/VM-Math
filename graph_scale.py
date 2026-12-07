"""Test frozen paired-graph training beyond the original evaluation lengths."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from graph_aggregation import inflate
from graph_invariance import compare
from graph_rank import Rank,graphs,tensors


@torch.no_grad()
def rounded_ties(model,rows,depth):
    a,x,m,_=tensors(rows)
    z=model(a,x,m,depth).numpy()
    return sum(len(set(np.round(y[:len(r[4])],6)))<len(r[4]) for y,r in zip(z,rows,strict=True))


def run(ck):
    t=time.process_time()
    torch.set_num_threads(1)
    panels={}
    for n,seed in ((11,715951),(13,915011)):
        raw=graphs(seed,160,(n,),(0,),padded=n)
        panels[n]=(raw,inflate(raw,seed+17,.4))
    result={}
    with np.load(ck,allow_pickle=False) as f:
        for seed in (7,23,41):
            for mode in ("supervised","paired"):
                name=f"s{seed}_{mode}"
                m=Rank()
                m.load_state_dict({k:torch.from_numpy(f[name+"_"+k]) for k in m.state_dict()})
                m.eval()
                result[name]={str(depth):{str(n):{**compare(m,*p,depth=depth),
                                                 "chain_with_score_ties":int(rounded_ties(m,p[0],depth))}
                                          for n,p in panels.items()} for depth in (4,8)}
    return {"runs":result,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2,sort_keys=True)+"\n")
