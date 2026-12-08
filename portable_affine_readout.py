"""Export a small exact LBFGS checkpoint without a pickle artifact."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import open_checked


def encode(x,arrays):
    if isinstance(x,torch.Tensor):
        a=x.detach().cpu().numpy()
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():raise ValueError("invalid optimizer tensor")
        key=f"value_{len(arrays)}"
        arrays[key]=a
        return {"tensor":key}
    if isinstance(x,dict):
        if any(type(k) not in (int,str) for k in x):raise ValueError("unsupported optimizer key")
        return {"dict":[[k,encode(v,arrays)] for k,v in x.items()]}
    if isinstance(x,(list,tuple)):
        return {"tuple" if isinstance(x,tuple) else "list":[encode(v,arrays) for v in x]}
    if x is None or type(x) in (float,int,bool,str):return x
    raise ValueError("unsupported optimizer state")


def decode(x,arrays,seen):
    if x is None or type(x) in (float,int,bool,str):return x
    if not isinstance(x,dict) or len(x)!=1:raise ValueError("invalid serialized tree")
    tag,p=next(iter(x.items()))
    if tag=="tensor":
        if p not in arrays.files or p=="metadata" or p in seen:raise ValueError("unused or repeated tensor")
        seen.add(p)
        a=arrays[p]
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():raise ValueError("invalid optimizer array")
        return torch.from_numpy(a.copy())
    if tag=="list":return [decode(v,arrays,seen) for v in p]
    if tag=="tuple":return tuple(decode(v,arrays,seen) for v in p)
    if tag=="dict":
        if not all(type(k) in (int,str) for k,_ in p) or len(p)!=len({k for k,_ in p}):raise ValueError("unexpected keys")
        return {k:decode(v,arrays,seen) for k,v in p}
    raise ValueError("unknown serialization format")


def dump(native,weights,out):
    arrays={}
    source=torch.load(native,map_location="cpu",weights_only=True)
    cfg=source["contract"]
    if cfg.get("readout_fit")=="frozen-float64-LBFGS":
        names=("out.weight","out.bias")
    elif cfg.get("scope")=="frozen first op only":
        names=("weight","bias")
    else:
        raise ValueError("wrong optimization checkpoint")
    with open_checked(weights) as w:
        if json.loads(str(w["metadata"]))!=source["contract"]:raise ValueError("wrong checkpoint pair")
        for name in names:
            if not torch.equal(source["model"][name].float(),torch.from_numpy(w[name].copy())):
                raise ValueError("readout export differs from optimizer")
    doc=dict(format="affine-readout-lbfgs-v1",inference_sha256=sha256(weights.read_bytes()).hexdigest(),
             snapshot=encode(source,arrays))
    if out.exists():raise FileExistsError(out)
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,**arrays,metadata=np.asarray(json.dumps(doc,allow_nan=False)))
    out.with_suffix(".tmp").replace(out)


def restore(out,weights):
    with open_checked(out) as z:
        doc=json.loads(str(z["metadata"]))
        if doc["format"]!="affine-readout-lbfgs-v1" or doc["inference_sha256"]!=sha256(weights.read_bytes()).hexdigest():
            raise ValueError("portable state/inference weights are not paired")
        used={"metadata"}
        v=decode(doc["snapshot"],z,used)
        if used!=set(z.files):raise ValueError("unrecognized companion data")
        return v


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("dump","restore"))
    p.add_argument("weights",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.action=="dump":dump(a.source,a.weights,a.output)
    else:
        if a.output.exists():raise FileExistsError(a.output)
        save(a.output,restore(a.source,a.weights))
