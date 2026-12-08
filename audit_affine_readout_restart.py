"""Restore a real intermediate portable checkpoint in a fresh process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_affine_readout import dump,restore


def same_values(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,torch.Tensor):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_values(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same_values(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def run(a):
    out=a.out
    part=out/"interruption"
    fresh=out/"new-process"
    if (fresh/"resume.pt").exists() or part.exists():
        raise FileExistsError("restart proof directories already exist")
    wall=perf_counter()
    args=[sys.executable,"fit_affine_readout.py","--base",str(a.base),"--threads",str(a.threads)]
    first=subprocess.run(args+["--out",str(part),"--stop-after-block","1"],check=True,capture_output=True,text=True,timeout=90)
    s=json.loads(first.stdout)
    if s["completed_blocks"]!=1 or len(s["history"])!=1 or s["paths"]:raise ValueError("first process did not stop early")
    companion=out/"interrupted.lbfgs.npz"
    dump(part/"resume.pt",part/"weights.npz",companion)
    checkpoint=restore(companion,part/"weights.npz")
    fresh.mkdir()
    save(fresh/"resume.pt",checkpoint)
    z=subprocess.run(args+["--out",str(fresh),"--resume"],check=True,capture_output=True,text=True,timeout=120)
    after=json.loads(z.stdout)
    if after["starting_block"]!=1 or after["completed_blocks"]!=4:raise ValueError("second process did not execute next blocks")
    expected=restore(a.companion,a.expected)
    actual=torch.load(fresh/"resume.pt",map_location="cpu",weights_only=True)
    if not same_values(actual,expected):raise ValueError("continuation state not exact")
    with np.load(a.expected,allow_pickle=False) as x,np.load(fresh/"weights.npz",allow_pickle=False) as y:
        same=set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files)
    if not same:raise ValueError("restored run reached different weights")
    return dict(start_block=1,finish_block=4,optimizer_same=True,export_values_same=True,
                weights_sha256=sha256((fresh/"weights.npz").read_bytes()).hexdigest(),
                original_sha256=sha256(a.expected.read_bytes()).hexdigest(),wall_seconds=perf_counter()-wall,
                intermediate_sha256=sha256(companion.read_bytes()).hexdigest(),
                long_paths=after["paths"],fresh_processes=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","expected","companion","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    print(json.dumps(run(a),indent=2,allow_nan=False))
