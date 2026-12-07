"""Capture the last valid swap result before codebook projection."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from latent_swap import Memory,VALUES,episodes
from latent_swap_projection import certificate,replay


@torch.no_grad()
def final_before_projection(m,data,period):
    a,b,c,d,y=data
    h=m.table(a)
    valid=a!=VALUES
    lengths=d.sum(1)
    final=torch.where(lengths[:,None]==0,a,torch.full_like(a,-1))
    start=time.perf_counter()
    for i in range(b.shape[1]):
        h=m.step(h,b[:,i],c[:,i],d[:,i],valid)
        end=(lengths==i+1)
        if (period and (i+1)%period==0) or bool(end.any()):
            labels=m.read(h).argmax(-1)
            final=torch.where(end[:,None],labels,final)
            if period and (i+1)%period==0:
                continuing=(lengths>i+1)[:,None]&valid
                restored=m.table(torch.where(valid,labels,a))
                h=torch.where(continuing[:,:,None],restored,h)
    elapsed=time.perf_counter()-start
    hit=(final==y)&valid
    return {"n":len(a),"exact_episode":int((hit|~valid).all(1).sum()),
            "slots_exact":int(hit.sum()),"slots_total":int(valid.sum()),"wall_s":elapsed}


def run(ck):
    t=time.process_time()
    torch.set_num_threads(1)
    panels={"fixed_1024":episodes(785171,80,(7,9),(1024,)),
            "mixed_with_zero":episodes(902186,96,(7,9),(0,17,79,231,512))}
    output={}
    with np.load(ck,allow_pickle=False) as z:
        for seed in (7,23,41):
            for h in (False,True):
                m=Memory(h)
                prefix=f"s{seed}_{'unchanged_mask' if h else 'all_slots'}"
                m.load_state_dict({k:torch.from_numpy(z[prefix+"_"+k]) for k in m.state_dict()})
                m.eval()
                table=certificate(m)
                output[prefix]={"old_fixed_1024":replay(m,panels["fixed_1024"],1),
                    "new":{label:{p:final_before_projection(m,d,p) for p in (1,4,16)} for label,d in panels.items()},
                    "step_certificate":table,
                    "terminal_capture_induction_every_step":table["swap_correct"]==table["swap_total"] and table["untouched_correct"]==VALUES}
    return {"results":output,"cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ck",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.ck),sort_keys=True,indent=2)+"\n")
