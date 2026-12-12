"""Portable tensor-and-JSON checkpoint. Loading does not execute pickle code."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def write(path, obj):
    arrays={}
    def encode(x):
        if isinstance(x,torch.Tensor):
            key=f"v{len(arrays)}"
            arrays[key]=x.detach().cpu().numpy()
            return ["tensor",key]
        if isinstance(x,dict):
            if any(type(k) not in (str,int) for k in x):
                raise ValueError("unexpected dictionary key")
            return ["dict",[[k,encode(v)] for k,v in x.items()]]
        if isinstance(x,(tuple,list)):
            return ["tuple" if isinstance(x,tuple) else "list",[encode(v) for v in x]]
        if type(x) in (bool,int,float,str,type(None)):
            return ["scalar",x]
        raise ValueError(f"unexpected object type: {type(x)}")
    header=json.dumps(encode(obj),allow_nan=False,separators=(",",":"))
    # Do not replace an established checkpoint on a portability check.
    with path.open("xb") as f:
        np.savez_compressed(f,manifest=np.asarray(header),**arrays)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        def restore(x):
            t,v=x
            if t=="tensor":
                return torch.from_numpy(data[v].copy())
            if t=="dict":
                return {k:restore(o) for k,o in v}
            if t in ("tuple","list"):
                return (tuple if t=="tuple" else list)(map(restore,v))
            if t=="scalar":
                return v
            raise ValueError("invalid manifest")
        return restore(json.loads(str(data["manifest"])))


def same(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if type(a)!=type(b):
        return False
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("portable",type=Path)
    a=p.parse_args()
    c=torch.load(a.native,weights_only=True,map_location="cpu")
    write(a.portable,c)
    if not same(c,read(a.portable)):
        raise ValueError("checkpoint changed during conversion")
    print(f"verified step {c['step']}: {a.portable.stat().st_size} bytes")
