"""Isolate distribution shift in the global size feature of frozen graph models."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from graph_aggregation import inflate
from graph_invariance import compare
from graph_rank import MAX,Rank,graphs


def capped(rows):
    res=[]
    for a,x,m,y,order in rows:
        z=x.copy()
        z[:,4]=np.minimum(z[:,4],5/MAX)
        res.append((a,z,m,y,order))
    return res


def run(ck):
    started=time.process_time()
    torch.set_num_threads(1)
    panels={}
    for n,seed in ((11,42482),(13,71061)):
        a=graphs(seed,160,(n,),(0,),padded=n)
        b=inflate(a,seed+7,.4)
        panels[n]={"base_size":(a,b),"training_range":(capped(a),capped(b))}
    results={}
    with np.load(ck,allow_pickle=False) as f:
        for seed in (7,23,41):
            for mode in ("supervised","paired"):
                name=f"s{seed}_{mode}"
                m=Rank()
                m.load_state_dict({k:torch.from_numpy(f[name+"_"+k]) for k in m.state_dict()})
                m.eval()
                results[name]={str(n):{k:compare(m,*a,depth=8) for k,a in modes.items()} for n,modes in panels.items()}
    return {"models":results,"cpu_s":time.process_time()-started,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
