"""Exhaust one-step latent-memory transitions, then test projected long replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from latent_swap import Memory,VALUES,episodes


@torch.no_grad()
def certificate(m):
    a=torch.arange(VALUES)
    codes=m.table(a)
    init=m.read(codes).argmax(1)
    self_good=int((init==a).sum())
    flag=torch.ones((VALUES,VALUES,1))
    own=codes[:,None,:].expand(-1,VALUES,-1)
    peer=codes[None,:,:].expand(VALUES,-1,-1)
    h=torch.tanh(m.update(torch.cat((own,peer,flag),dim=2)))
    correct=int((m.read(h).argmax(-1)==a[None,:]).sum())
    if m.hard:
        unaffected=self_good
    else:
        s=torch.tanh(m.update(torch.cat((codes,codes,torch.zeros((VALUES,1))),dim=1)))
        unaffected=int((m.read(s).argmax(-1)==a).sum())
    return {"initial_correct":self_good,"initial_total":VALUES,"swap_correct":correct,
            "swap_total":VALUES**2,"untouched_correct":unaffected,
            "project_every_step_induction":self_good==unaffected==VALUES and correct==VALUES**2}


@torch.no_grad()
def replay(m,data,period):
    a,b,c,d,y=data
    h=m.table(a)
    valid=a!=VALUES
    begin=time.perf_counter()
    for i in range(b.shape[1]):
        h=m.step(h,b[:,i],c[:,i],d[:,i],valid)
        if period and (i+1)%period==0:
            state=torch.where(valid,m.read(h).argmax(-1),a)
            h=m.table(state)
    p=m.read(h).argmax(-1)
    elapsed=time.perf_counter()-begin
    return {"full_correct":int(((p==y)|~valid).all(1).sum()),
            "total":len(y),"correct_slots":int(((p==y)&valid).sum()),
            "slots":int(valid.sum()),"wall_s":elapsed}


def run(path):
    start=time.process_time()
    torch.set_num_threads(1)
    env={n:episodes(s,90,(9,),(n,)) for n,s in ((64,819313),(256,171188),(1024,774897))}
    output={}
    with np.load(path,allow_pickle=False) as z:
        for seed in (7,23,41):
            for hard in (False,True):
                m=Memory(hard)
                key=f"s{seed}_{'unchanged_mask' if hard else 'all_slots'}"
                m.load_state_dict({k:torch.from_numpy(z[key+"_"+k]) for k in m.state_dict()})
                m.eval()
                output[key]={"certificate":certificate(m),
                    "panels":{n:{i:replay(m,a,i) for i in (0,1,4,16)} for n,a in env.items()}}
    return {"models":output,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
