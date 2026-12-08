"""Check compact weight storage with the existing CPU float32 forward."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_affine_register_transfer import load,predicts
from fit_affine_readout import collect,domain,measure
from portable_optimizer import open_checked
from train_neural_affine_register import Register,sample


MODES=("fp16","int8","int4")


def pack4(x):
    if x.dtype!=np.int8 or (np.abs(x.astype(np.int16))>7).any():raise ValueError("signed 4-bit codes required")
    a=(x.flatten().astype(np.int16)+8).astype(np.uint8)
    if len(a)%2:a=np.pad(a,(0,1),constant_values=8)
    return a[::2]|(a[1::2]<<4)


def unpack4(x,shape):
    n=int(np.prod(shape))
    if x.dtype!=np.uint8 or x.ndim!=1 or len(x)!=(n+1)//2:raise ValueError("invalid packed weights")
    o=np.empty(len(x)*2,np.int16)
    o[::2]=x&15
    o[1::2]=x>>4
    return (o[:n]-8).astype(np.int8).reshape(shape)


def dump(net,conf,original_path,dest,mode):
    fields={}
    info={}
    for name,t in net.state_dict().items():
        a=t.detach().numpy()
        if mode=="fp16":
            fields[name]=a.astype(np.float16)
            info[name]=dict(encoding="fp16",shape=a.shape)
        elif a.ndim==2 and mode in ("int8","int4"):
            cap=127 if mode=="int8" else 7
            s=np.maximum(np.max(np.abs(a),axis=1),np.float32(1e-12))/cap
            values=np.clip(np.rint(a/s[:,None]),-cap,cap).astype(np.int8)
            fields[name]=values if mode=="int8" else pack4(values)
            fields[name+".scale"]=s.astype(np.float32)
            info[name]=dict(encoding=mode,shape=a.shape)
        elif a.ndim==1 and mode in ("int8","int4"):
            fields[name]=a.copy()
            info[name]=dict(encoding="fp32",shape=a.shape)
        else:
            raise ValueError("unknown mode or weight layout")
    meta=dict(architecture=conf,source_sha256=sha256(original_path.read_bytes()).hexdigest(),mode=mode,layout=info)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,sort_keys=True)),**fields)
    dest.with_suffix(".tmp").replace(dest)


def restore(p,source):
    with open_checked(p) as z:
        m=json.loads(str(z["metadata"]))
        if m["source_sha256"]!=source:raise ValueError("storage archive does not match source model")
        conf=m["architecture"]
        net=Register(modulus=conf["modulus"],ring=conf["ring"])
        ref=net.state_dict()
        if set(ref)!=set(m["layout"]):raise ValueError("wrong stored architecture")
        found={"metadata"};weights={}
        for name,ft in m["layout"].items():
            shp=tuple(ft["shape"]);mode=ft["encoding"]
            if shp!=tuple(ref[name].shape):raise ValueError("wrong storage tensor shape")
            raw=z[name];found.add(name)
            if mode in ("int4","int8"):
                scale=z[name+".scale"];found.add(name+".scale")
                if not (scale.dtype==np.float32 and scale.shape==(shp[0],) and (scale>0).all()):
                    raise ValueError("bad quantization scale")
                codes=unpack4(raw,shp) if mode=="int4" else raw
                if not (codes.dtype==np.int8 and codes.shape==shp):raise ValueError("bad stored codes")
                weights[name]=torch.from_numpy(codes.astype(np.float32)*scale[:,None])
            elif mode in ("fp16","fp32"):
                if raw.shape!=shp or raw.dtype!=(np.float16 if mode=="fp16" else np.float32):raise ValueError("bad float format")
                weights[name]=torch.from_numpy(raw.astype(np.float32))
            else:raise ValueError("bad quantization mode")
        if found!=set(z.files) or any(not torch.isfinite(w).all() for w in weights.values()):raise ValueError("bad archive validation")
        net.load_state_dict(weights,strict=True)
        return net.eval(),m


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    x,y=domain()
    originals,release=load(a.base)
    baseline=None
    data={}
    if a.incumbent is not None:
        baseline,inc=load(a.incumbent)
        if release["readout_parent_sha256"]!=sha256(a.incumbent.read_bytes()).hexdigest() or inc["seed"]!=release["seed"]:
            raise ValueError("wrong original readout baseline")
    if release.get("readout_fit")!="frozen-float64-LBFGS":raise ValueError("expected frozen refit")
    zero=release.get("typed_multiply_by_zero",False)
    if zero:
        from fit_affine_zero_extension import full_domain,panel
        x,y=full_domain()
    a.out.mkdir(parents=True,exist_ok=True)
    for n,count in ((128,256),(512,128),(1024,64)):
        if zero:
            inp,gold,dg=panel(7650102,n,count)
            data[n]=((*inp,gold),dg)
        else:
            dat,raw=sample(n,count,np.random.default_rng(np.random.SeedSequence([3122784,n,count])),"long",modulus=31)
            data[n]=(dat,sha256(json.dumps(raw,separators=(",",":")).encode()).hexdigest())
    out={}
    digest=sha256(a.base.read_bytes()).hexdigest()
    reference=collect(originals,x)[1]
    for mode in ("pre_readout","fp32",*MODES):
        if mode=="pre_readout" and baseline is None:continue
        if mode in MODES:
            dst=a.out/f"{mode}.npz"
            dump(originals,release,a.base,dst,mode)
            net,_=restore(dst,digest)
        else:
            dst=a.incumbent if mode=="pre_readout" else a.base
            net=baseline if mode=="pre_readout" else originals
        z=collect(net,x)[1]
        paths={}
        for n,((h,o,k,y2),dg) in data.items():
            t1=perf_counter()
            got=predicts(net,(h,o,k),"hard-indexed" if zero else "hard").eq(y2)
            paths[n]=dict(rows=len(h),strict=int(got.all(1).sum()),final=int(got[:,-1].sum()),seconds=perf_counter()-t1,
                    inputs_sha256=dg)
        out[mode]=dict(one_step=measure(z,y),paths=paths,changed_choice=int(z.argmax(1).ne(reference.argmax(1)).sum()),
                    bytes=dst.stat().st_size,sha256=sha256(dst.read_bytes()).hexdigest())
    return dict(seed=release["seed"],includes_multiply_zero=zero,source_sha256=digest,evaluated_modes=out,
                scope="storage only; restores float32 CPU execution, not a low-precision kernel",
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--incumbent",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
