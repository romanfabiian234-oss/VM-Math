"""Run actual warmup-to-planner checkpoints twice, one with a controlled pause."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch


def state_audit(a,b):
    if a["step"]!=b["step"] or a["contract"]!=b["contract"] or a["history"]!=b["history"]:
        raise ValueError("model metadata or batch metrics changed after restart")
    if a["optimizer"]["param_groups"]!=b["optimizer"]["param_groups"]:
        raise ValueError("optimizer settings changed after restart")
    x,y=a["optimizer"]["state"],b["optimizer"]["state"]
    if x.keys()!=y.keys() or a["model"].keys()!=b["model"].keys():
        raise ValueError("checkpoint state shape changed")
    par={k:torch.equal(v,b["model"][k]) for k,v in a["model"].items()}
    moments=[torch.equal(x[k][i],y[k][i]) for k in x for i in x[k]]
    if not all(par.values()) or not all(moments):
        raise ValueError("resume is not exact under matched thread/time conditions")
    return dict(checkpoint_step=a["step"],weight_tensors=len(par),optimizer_tensors=len(moments))


def run(a):
    start=perf_counter()
    with TemporaryDirectory(prefix="vm-language-restart-",dir=a.scratch) as d:
        d=Path(d)
        command=[sys.executable,"train_language_denoising.py","--gsm",str(a.gsm),"--corpus",str(a.corpus),
                 "--arm","ordered","--seed","37","--warm-steps","3","--fit-steps","4","--threads",str(a.threads)]
        def launch(out,*flags):
            t=perf_counter()
            p=subprocess.run([*command,"--out",str(out),*flags],check=True,capture_output=True,text=True,timeout=120)
            return perf_counter()-t,p.stdout
        unbroken,first=launch(d/"unbroken")
        pause,pa=launch(d/"split","--pause-after","3")
        boundary=torch.load(d/"split"/"resume.pt",weights_only=True,map_location="cpu")
        if boundary["step"]!=3 or (d/"split"/"result.json").exists():
            raise ValueError("a pause was not checkpointed separately")
        continuation,post=launch(d/"split","--resume")
        z=[torch.load(d/x/"resume.pt",weights_only=True,map_location="cpu") for x in ("unbroken","split")]
        checked=state_audit(*z)
        files=[sha256((d/f/"weights.npz").read_bytes()).hexdigest() for f in ("unbroken","split")]
        return dict(**checked,weights_sha256=files,bit_exact_files=files[0]==files[1],warm_phase_steps=3,
                    measured_wall_seconds=dict(unbroken=unbroken,paused_to_boundary=pause,resumed=continuation,total=perf_counter()-start),
                    scope="controlled process shutdown at warmup boundary; same CPU/thread/software")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","corpus","scratch"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
