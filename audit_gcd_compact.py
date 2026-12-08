"""Post-training packed quantization of learned GCD cells, without retraining."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from portable_optimizer import open_checked,public_model
from train_discrete_gcd import Cells,audit

LEVELS={8:127,4:7,2:1}
KEYS=("cmp","seen","dispatch","sub")


def quantize(weights,bits,out):
    qmax=LEVELS[bits]
    state,info=public_model(weights)
    expected=Cells().state_dict()
    if state.keys()!=expected.keys():raise ValueError("not a GCD cell checkpoint")
    values=[];scales=[]
    for k,v in expected.items():
        p=state[k].detach().numpy()
        if p.shape!=tuple(v.shape) or p.dtype.kind!="f" or not np.isfinite(p).all():raise ValueError("invalid parameters")
        scale=np.float32(max(float(np.abs(p).max()),1e-9)/qmax)
        q=(np.rint(p/scale).clip(-qmax,qmax).astype(np.int16)+qmax).astype(np.uint8).ravel()
        values.append(q);scales.append(scale)
    q=np.concatenate(values);scales=np.asarray(scales,dtype=np.float32)
    per=8//bits
    q=np.pad(q,(0,(-len(q))%per))
    packed=np.bitwise_or.reduce(q.reshape(-1,per)<<np.arange(0,8,bits,dtype=np.uint8),axis=1)
    if out.exists():raise FileExistsError(out)
    with out.open("wb") as f:
        np.savez_compressed(f,packed=packed,scales=scales,
             metadata=np.asarray(json.dumps(dict(version=1,bits=bits,seed=info["seed"],
             float_sha256=sha256(weights.read_bytes()).hexdigest()),sort_keys=True)))


def load(out):
    model=Cells().eval(); target=model.state_dict()
    with open_checked(out) as z:
        if set(z.files)!={"metadata","packed","scales"}:raise ValueError("unexpected compact keys")
        m=json.loads(str(z["metadata"]))
        if m["version"]!=1 or m["bits"] not in LEVELS:raise ValueError("unknown archive")
        data=z["packed"];scales=z["scales"]
    bits=m["bits"]; qmax=LEVELS[bits];per=8//bits
    n=sum(t.numel() for t in target.values())
    if data.shape!=((n+per-1)//per,) or data.dtype!=np.uint8 or scales.dtype!=np.float32 or scales.shape!=(len(target),):
        raise ValueError("malformed compact payload")
    if not np.isfinite(scales).all() or (scales<=0).any():raise ValueError("invalid compact scale")
    full=((data[:,None]>>np.arange(0,8,bits,dtype=np.uint8))&((1<<bits)-1)).ravel()[:n]
    if (full>2*qmax).any():raise ValueError("unused quantized code")
    signed=full.astype(np.int16)-qmax
    idx=0
    for (k,t),s in zip(target.items(),scales):
        stop=idx+t.numel()
        vals=(signed[idx:stop].astype(np.float32)*s).reshape(tuple(t.shape))
        target[k]=torch.from_numpy(vals.copy());idx=stop
    model.load_state_dict(target)
    return model,m


def run(paths,out):
    out.mkdir(parents=True,exist_ok=True)
    res={}
    for fi in paths:
        base=Cells().eval();s,m=public_model(fi);base.load_state_dict(s)
        t=base.compiled(); seed=m["seed"];tag=f"seed{seed}"
        res[tag]={}
        for bits in LEVELS:
            w=out/f"neural-gcd-discrete-v1-{seed}-int{bits}.npz"
            if not w.exists():quantize(fi,bits,w)
            q,meta=load(w)
            if meta["seed"]!=seed or meta["bits"]!=bits or meta["float_sha256"]!=sha256(fi.read_bytes()).hexdigest():
                raise ValueError("packed artifact provenance differs")
            tq=q.compiled();differences={key:int(np.count_nonzero(getattr(t,key)!=getattr(tq,key))) for key in KEYS}
            local=q.audit_local()
            results={str(n):audit(tq,n) for n in (6,12,24,40,64)}
            res[tag][str(bits)]=dict(archive_bytes=w.stat().st_size,
                checkpoint_sha256=sha256(w.read_bytes()).hexdigest(),precision_mode="unpack, dequantize to FP32, compile argmax",
                source_bytes=fi.stat().st_size,source_sha256=meta["float_sha256"],
                unequal_local_decisions=differences,local=local,results=results)
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a.weights,a.out),indent=2,allow_nan=False))
