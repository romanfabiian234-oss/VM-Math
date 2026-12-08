"""Export or recover trusted AdamW continuation state without pickle artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from learned_arithmetic_chain import save

LIMIT=24_000_000
STATE_FIELDS={"step","exp_avg","exp_avg_sq","max_exp_avg_sq"}
RNG_KEY="cpu_rng"


def _checked_rng(a):
    if a.dtype!=np.uint8 or a.ndim!=1 or not 1<=len(a)<=16_384:
        raise ValueError("unsupported CPU RNG state")
    return a


def open_checked(path):
    if path.stat().st_size>LIMIT:
        raise ValueError("archive exceeds the checkpoint budget")
    with ZipFile(path) as z:
        entries=z.infolist()
        if len(entries)>512 or sum(x.file_size for x in entries)>3*LIMIT:
            raise ValueError("unsafe expanded archive size")
        if len({x.filename for x in entries})!=len(entries) or any(
           "/" in x.filename or not x.filename.endswith(".npy") for x in entries):
            raise ValueError("unexpected archive members")
    return np.load(path,allow_pickle=False)


def public_model(weights):
    with open_checked(weights) as z:
        contract=json.loads(str(z["metadata"]))
        model={k:torch.from_numpy(z[k].copy()) for k in z.files if k not in ("metadata","vocab")}
    return model,contract


def dump(native,weights,destination):
    if destination.exists():
        raise FileExistsError(destination)
    source=torch.load(native,map_location="cpu",weights_only=True)
    model,contract=public_model(weights)
    if source["contract"]!=contract or model.keys()!=source["model"].keys() or any(
       not torch.equal(v,source["model"][k]) for k,v in model.items()):
        raise ValueError("weights are not the checkpoint's exact model")
    opt=source["optimizer"]
    data={}
    for i,values in opt["state"].items():
        if type(i) is not int or not set(values)<=STATE_FIELDS:
            raise ValueError("unexpected optimizer state")
        for k,v in values.items():
            if not isinstance(v,torch.Tensor) or not torch.is_floating_point(v) or not bool(torch.isfinite(v).all()):
                raise ValueError("unsupported optimizer tensor")
            data[f"adam.{i}.{k}"]=v.detach().numpy()
    if not data or not source["step"]>0:
        raise ValueError("missing trained optimizer state")
    rng=source.get("rng")
    if rng is not None:
        if not isinstance(rng,torch.Tensor):
            raise ValueError("CPU RNG state must be a tensor")
        data[RNG_KEY]=_checked_rng(rng.detach().numpy())
    info=dict(version=1,weights_sha256=sha256(weights.read_bytes()).hexdigest(),
              contract=contract,step=source["step"],history=source["history"],
              optimizer_groups=opt["param_groups"])
    if rng is not None:
        info["has_cpu_rng"]=True
    if "warmup_metrics" in source:
        metrics=source["warmup_metrics"]
        if not isinstance(metrics,dict):
            raise ValueError("warmup metrics must be a JSON object")
        info["warmup_metrics"]=metrics
    tmp=destination.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data,metadata=np.asarray(json.dumps(info,sort_keys=True,allow_nan=False)))
    tmp.replace(destination)


def restore(weights,portable,destination):
    if destination.exists():
        raise FileExistsError(destination)
    model,contract=public_model(weights)
    with open_checked(portable) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["version"]!=1 or meta["weights_sha256"]!=sha256(weights.read_bytes()).hexdigest()            or meta["contract"]!=contract or type(meta["step"]) is not int or meta["step"]<1:
            raise ValueError("not the published optimizer companion for these weights")
        groups=meta["optimizer_groups"]
        names=[i for g in groups for i in g["params"]]
        if not all(type(i) is int and 0<=i<len(names) for i in names) or len(set(names))!=len(names):
            raise ValueError("invalid parameter groups")
        for g in groups:
            if "betas" in g:
                g["betas"]=tuple(g["betas"])
        state={}
        has_rng=meta.get("has_cpu_rng",False)
        if type(has_rng) is not bool or has_rng!=(RNG_KEY in z.files):
            raise ValueError("CPU RNG receipt differs from archive")
        for key in z.files:
            if key in ("metadata",RNG_KEY):
                continue
            prefix,i,field=key.split(".")
            if prefix!="adam" or int(i) not in names or field not in STATE_FIELDS:
                raise ValueError("unexpected optimizer member")
            array=z[key]
            if array.dtype.kind!="f" or not bool(np.isfinite(array).all()):
                raise ValueError("invalid optimizer array")
            state.setdefault(int(i),{})[field]=torch.from_numpy(array.copy())
        if not state or any(not {"step","exp_avg","exp_avg_sq"}<=set(x) for x in state.values()):
            raise ValueError("incomplete optimizer moments")
        out=dict(step=meta["step"],model=model,optimizer=dict(state=state,param_groups=groups),
                 history=meta["history"],contract=contract)
        if has_rng:
            out["rng"]=torch.from_numpy(_checked_rng(z[RNG_KEY]).copy())
        if "warmup_metrics" in meta:
            if not isinstance(meta["warmup_metrics"],dict):
                raise ValueError("invalid warmup metrics")
            out["warmup_metrics"]=meta["warmup_metrics"]
    save(destination,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("dump","restore"))
    p.add_argument("weights",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    if a.mode=="dump":
        dump(a.source,a.weights,a.destination)
    else:
        restore(a.weights,a.source,a.destination)
