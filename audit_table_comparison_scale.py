"""Check the frozen neural comparison head beyond the training numeric range."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_table_comparison_precision import evaluate
from portable_optimizer import public_model
from train_table_comparison_factor import Compare,HOLD,assemble,draw


def shifted():
    for exponent in (-16,-8,0,8,16):
        for offset in (0.,8.):
            for mode in ("ordinary","adjacent"):
                seed=760000+(exponent+16)*32+int(offset)*2+int(mode=="adjacent")
                raw=draw(seed,512,8,5,True,HOLD)
                _,_,x,p,_,_=raw
                # Scale all table cells before freezing float32 inputs.
                x[...] = np.ldexp(x+np.float32(offset), exponent)
                i=np.arange(len(p));a=(i,p[:,0],p[:,2]);b=(i,p[:,1],p[:,2])
                if mode=="adjacent":
                    sign=np.where(i%2,np.float32(np.inf),np.float32(-np.inf))
                    x[b]=np.nextafter(x[a],sign)
                assert np.all(np.isfinite(x)) and np.all(x[a]!=x[b])
                panel=tuple(assemble(raw,*z) for z in ((0,0,0),(0,1,0),(1,0,0),(1,1,0)))
                yield f"2^{exponent};offset={offset:g};{mode}",panel


def run(weights):
    data=list(shifted())
    outs={}
    for w in weights:
        state,cfg=public_model(w)
        m=Compare(cfg["arm"]).eval();m.load_state_dict(state)
        outs[f'{cfg["seed"]}-{cfg["arm"]}']=evaluate(m,data)
    seals={k:sha256(b"".join(t.numpy().tobytes() for row in panel for t in row[:4])).hexdigest() for k,panel in data}
    return dict(results=outs,input_seals=seals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a.weights),indent=2,allow_nan=False))
