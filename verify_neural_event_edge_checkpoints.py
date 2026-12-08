"""Round-trip event-edge AdamW checkpoints through their non-pickle public companion."""
import argparse
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import torch

from portable_optimizer import dump, restore
from train_value_support_verifier import atom


def same(a,b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,Mapping):
        return isinstance(b,Mapping) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if type(a) is not type(b):
        return False
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def run(root,name,out,threads,arms=("linked","detached"),fit_group=None):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    c=process_time()
    out.parent.mkdir(parents=True,exist_ok=True)
    result={}
    for seed in (37,83):
        for arm in arms:
            key=f"{name}-fit-{fit_group+'-' if fit_group else ''}{arm}-{seed}"
            p=root/key
            result0=json.loads((p/"result.json").read_text())
            weights=p/"weights.npz"
            saved=p/"resume.pt"
            artifact=out.parent/f"{key}-optimizer.npz"
            dump(saved,weights,artifact)
            with TemporaryDirectory(dir=out.parent) as tmp:
                back=Path(tmp)/"resume.pt"
                restore(weights,artifact,back)
                a=torch.load(saved,weights_only=True,map_location="cpu")
                b=torch.load(back,weights_only=True,map_location="cpu")
                if a["step"]!=result0["steps"] or not same(a,b):
                    raise ValueError(f"resume round-trip differs: {key}")
            result[key]=dict(step=a["step"],weights_sha256=result0["weights_sha256"],
                optimizer_sha256=sha256(artifact.read_bytes()).hexdigest(),checkpoint_readback_exact=True)
    atom(out,dict(results=result,gate=True,cpu_seconds=process_time()-c))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--arms",nargs="+",choices=("linked","detached","aligned","permuted","full","swapped","permuted","hard","easy","shuffled","contrast","paired","loo","control","structured","scalar","independent-query","independent-evidence","conditional-query","conditional-evidence","shell","original","ordinal","relational","lexical","attended","global","joint","factorized","shared","scrambled","scoped","pooled","context"),
                   default=("linked","detached"))
    p.add_argument("--fit-group",choices=("original","variation","mixture"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    run(a.root,a.name,a.out,a.threads,a.arms,a.fit_group)
