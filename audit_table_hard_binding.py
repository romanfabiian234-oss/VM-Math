"""Evaluate soft or hard deployment of the same table model, without an exact solver."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from portable_optimizer import public_model
from train_table_comparison_factor import Compare, HOLD, assemble, draw, seal


PANEL_SPECS = {"tie": (889700, 0), "one_ulp": (889701, -1),
               "gap_0.001": (889702, .001), "gap_0.01": (889703, .01), "gap_0.1": (889704, .1)}


def panels():
    yield "original_held", seal()["held"][0]
    for name, (seed, gap) in PANEL_SPECS.items():
        raw=draw(seed,512,8,5,True,HOLD,tie=gap==0)
        _,_,x,p,dirs,_=raw
        i=np.arange(len(p));k=(i,p[:,0],p[:,2]);j=(i,p[:,1],p[:,2])
        signed=np.where((i//2)%2,1.,-1.).astype(np.float32)
        if gap < 0:
            x[j]=np.nextafter(x[k],np.copysign(np.float32(np.inf),signed))
        elif gap > 0:
            x[j]=x[k]+signed*np.float32(gap)
        assert np.isfinite(x).all() and np.all((x[k]==x[j])==(gap==0))
        yield name,tuple(assemble(raw,*flags) for flags in ((0,0,0),(0,1,0),(1,0,0),(1,1,0)))


@torch.inference_mode()
def compare(model,panel):
    soft=[];hard=[];full=[];direction=[];hard_zero=[];collapsed=[];soft_fp=[];hard_fp=[]
    for r,c,x,q,y,p,ds in panel:
        s, loc, op=model(r,c,x,q)
        at=torch.stack([v.argmax(1) for v in loc],1)
        j=torch.arange(len(at))
        a,b=x[j,at[:,0],at[:,2]],x[j,at[:,1],at[:,2]]
        w=model.readout(a,b,op)
        soft.append(s.gt(0).eq(y));hard.append(w.gt(0).eq(y))
        full.append(at.eq(p).all(1));direction.append(op.gt(0).eq(ds.bool()))
        hard_zero.append(w.eq(0));collapsed.append(at[:,0].eq(at[:,1]))
        soft_fp.append(s.gt(0)&~y);hard_fp.append(w.gt(0)&~y)
    hit=lambda a:torch.stack(a).all(0)
    old,new=hit(soft),hit(hard)
    return dict(n=len(old),soft=int(old.sum()),hard=int(new.sum()),
                repairs=int((~old&new).sum()),regressions=int((old&~new).sum()),
                roles=int(hit(full).sum()),direction=int(hit(direction).sum()),
                hard_zero_quartets=int(hit(hard_zero).sum()),
                any_collapsed_roles=int(torch.stack(collapsed).any(0).sum()),
                soft_false_positive_queries=int(torch.stack(soft_fp).sum()),
                hard_false_positive_queries=int(torch.stack(hard_fp).sum()))


def run(weights):
    data = list(panels())
    result={}
    for path in weights:
        t=perf_counter()
        state, cfg=public_model(path)
        model=Compare(cfg["arm"]).eval()
        model.load_state_dict(state)
        groups={}
        for name,panel in data:
            v=compare(model,panel)
            v["inputs_sha256"]=sha256(b"".join(t.numpy().tobytes() for d in panel for t in d[:4])).hexdigest()
            groups[name]=v
        result[f'{cfg["seed"]}-{cfg["arm"]}']=dict(panels=groups,wall_seconds=perf_counter()-t)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(a.weights),indent=2,allow_nan=False))
