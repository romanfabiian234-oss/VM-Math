"""Standalone typed neural demonstration of arithmetic mod 31."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from audit_quantized_affine_register import restore


ARCHIVES={
    37:("c8d42fb2041ca500e8fe99307c56bf067fae637556a4ca78ac682408e9c06948",
        "f9993f1b1713edb9904987248e80fd2c2505949e89f317e9d71cedb480604e66"),
    83:("be175352b8e015a633dc80708b83536ede2c84eef9ec76843bf73e9cdbbeac3a",
        "9da273261e9678d66179e7d1ae1fdb98b433a692c5ce4bf130f127581b220395"),
}
ALLOWED={"add":0,"sub":1,"mul":2,"div":3}
ROOT=Path(__file__).resolve().parent


def verify_int(x):
    return type(x) is int and 0<=x<31


def canonical_cases(doc):
    if not isinstance(doc,list) or not 1<=len(doc)<=128:
        raise ValueError("request must be an array of 1 to 128 programs")
    out=[]
    for i,b in enumerate(doc):
        if not isinstance(b,dict) or set(b)!={"start","steps"} or not verify_int(b["start"]):
            raise ValueError(f"program {i}: use integer start in 0..30 and a steps array")
        z=b["steps"]
        if not isinstance(z,list) or not 1<=len(z)<=1024:
            raise ValueError(f"program {i}: use 1 to 1024 operations")
        moves=[]
        for p,step in enumerate(z):
            if (not isinstance(step,list) or len(step)!=2 or not isinstance(step[0],str)
                    or step[0] not in ALLOWED or not verify_int(step[1])):
                raise ValueError(f"program {i}, step {p}: use [add|sub|mul|div, integer 0..30]")
            if step[0]=="div" and step[1]==0:
                raise ValueError(f"program {i}, step {p}: division by zero is undefined")
            moves.append((ALLOWED[step[0]],step[1]))
        out.append((b["start"],moves))
    return out


def model_for(seed):
    archive,origin=ARCHIVES[seed]
    path=ROOT/"checkpoints"/f"neural-affine-storage-zero31-{seed}-int8.npz"
    if path.stat().st_size>128*1024 or sha256(path.read_bytes()).hexdigest()!=archive:
        raise ValueError("published compressed weight hash mismatch")
    net,m=restore(path,origin)
    if m["architecture"].get("modulus")!=31 or not m["architecture"].get("typed_multiply_by_zero") or m["mode"]!="int8":
        raise ValueError("compressed archive not certified for this interface")
    return net,archive


@torch.inference_mode()
def infer(net,cases,trace=False):
    grouped={}
    for i,(init,p) in enumerate(cases):
        grouped.setdefault(len(p),[]).append((i,init,p))
    results=[None]*len(cases)
    for size,block in grouped.items():
        x=torch.tensor([r[1] for r in block]);ops=torch.tensor([r[2] for r in block])
        z=net(x,ops[:,:,0].contiguous(),ops[:,:,1].contiguous(),"hard-indexed")
        preds=z.argmax(-1).tolist()
        for (i,x,p),row in zip(block,preds,strict=True):
            results[i]=dict(result=row[-1],steps=size)
            if trace:results[i]["trace"]=row
    return results


def run(a):
    torch.set_num_threads(a.threads)
    if a.input=="-":
        raw=sys.stdin.buffer.read(512*1024+1)
    else:
        with Path(a.input).open("rb") as f:
            raw=f.read(512*1024+1)
    if len(raw)>512*1024:raise ValueError("input JSON exceeds 512 KiB")
    cases=canonical_cases(json.loads(raw))
    model,sha=model_for(a.seed)
    tick=perf_counter()
    z=infer(model,cases,a.trace)
    return dict(schema="vm-math-neural-affine-mod31-v1",modulus=31,seed=a.seed,
                archived_weights_sha256=sha,results=z,compute_seconds=perf_counter()-tick)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",help="JSON path, or - for stdin")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--trace",action="store_true")
    try:
        print(json.dumps(run(p.parse_args()),allow_nan=False))
    except (OSError,ValueError) as e:
        print(str(e),file=sys.stderr)
        raise SystemExit(2) from None
