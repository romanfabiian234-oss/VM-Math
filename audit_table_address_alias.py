"""Read-only probes for numeric-table row/column name overload at fixed semantics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_table_comparison_precision import evaluate
from portable_optimizer import public_model
from train_table_comparison_factor import Compare, HOLD, assemble, draw


def make():
    flags=((0,0,0),(0,1,0),(1,0,0),(1,1,0))
    for size,(rows,cols) in {"base":(8,5),"wider":(16,11)}.items():
        raw=draw(930119 if size=="base" else 930121,512,rows,cols,True,HOLD)
        i=np.arange(512);r,c,_,p,_,_=raw
        for variant in ("distinct","left_common_column","right_common_column","unrelated_collision"):
            col=c.copy()
            if variant=="left_common_column":
                col[i,p[:,2]]=r[i,p[:,0]]
            elif variant=="right_common_column":
                col[i,p[:,2]]=r[i,p[:,1]]
            elif variant=="unrelated_collision":
                nonarg=(p[:,0]+1)%rows
                nonarg=np.where(nonarg==p[:,1],(nonarg+1)%rows,nonarg)
                col[i,(p[:,2]+1)%cols]=r[i,nonarg]
            z=(raw[0],col,*raw[2:])
            groups=tuple(assemble(z,*f) for f in flags)
            yield f"{size}:{variant}",groups


def run(weights):
    data=list(make());out={}
    quals={k:sha256(b"".join(v.numpy().tobytes() for row in p for v in row[:4])).hexdigest() for k,p in data}
    for path in weights:
        state,meta=public_model(path)
        model=Compare(meta["arm"]).eval()
        model.load_state_dict(state)
        x=evaluate(model,data)
        out[f'{meta["seed"]}-{meta["arm"]}']=x
    return dict(results=out,input_seals=quals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(a.weights),indent=2,allow_nan=False))
