"""Export exact paired CPU-checkpoints, restore-verify them, and redact local queue paths."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import process_time

import torch

from portable_optimizer import dump,restore
from train_value_support_verifier import atom


def digest(p):return sha256(p.read_bytes()).hexdigest()


def same_tensors(x,y):
    if isinstance(x,torch.Tensor):
        return (isinstance(y,torch.Tensor) and x.dtype==y.dtype and x.shape==y.shape and
                x.detach().contiguous().numpy().tobytes()==y.detach().contiguous().numpy().tobytes())
    if isinstance(x,dict):
        # PyTorch state_dict carries OrderedDict; the portable format names
        # tensors by key. Its public restore legitimately uses a plain dict.
        return isinstance(y,dict) and x.keys()==y.keys() and all(same_tensors(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return type(x)==type(y) and len(x)==len(y) and all(same_tensors(a,b) for a,b in zip(x,y))
    return type(x)==type(y) and x==y


def copy_or_verify(src,dst):
    if dst.exists():
        if digest(src)!=digest(dst):raise FileExistsError(dst)
    else:
        with dst.with_suffix(".tmp").open("wb") as out,src.open("rb") as inp:
            shutil.copyfileobj(inp,out)
        dst.with_suffix(".tmp").replace(dst)


def execute(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    model={};audits={}
    with TemporaryDirectory(dir=a.out.parent) as t:
        work=Path(t)
        for name in a.fits:
            st=a.root/name
            r=json.loads((st/"result.json").read_text());n=r["config"]["steps"]
            weights=a.weights_dir/f"{name}-step{n}.npz";copy_or_verify(st/"weights.npz",weights)
            if digest(weights)!=r["weights_sha256"]:raise ValueError((name,"different trained model"))
            portable=a.weights_dir/f"{name}-step{n}.adam.npz"
            if not portable.exists():dump(st/"resume.pt",weights,portable)
            regenerated=work/"restore.pt"
            restore(weights,portable,regenerated)
            original=torch.load(st/"resume.pt",weights_only=True,map_location="cpu")
            renewed=torch.load(regenerated,weights_only=True,map_location="cpu")
            if not same_tensors(original,renewed):raise ValueError((name,"different exact optimizer/resume state"))
            regenerated.unlink()
            full=a.reports_dir/f"{name}.json.gz"
            full.write_bytes(gzip.compress((st/"result.json").read_bytes(),mtime=0))
            model[name]=dict(steps=n,weights=str(weights.name),weights_sha256=digest(weights),optimizer=str(portable.name),
                optimizer_sha256=digest(portable),fit_cpu_seconds=r.get("fit_cpu_seconds",r.get("cpu_seconds")),bits_exact_resume=True,evidence=str(full.name),
                evidence_sha256=digest(full),summary={k:v.get("counts",v) if isinstance(v,dict) else v for k,v in r["results"].items()})
        for name in a.audits:
            raw=a.root/name/"result.json";r=json.loads(raw.read_text())
            full=a.reports_dir/f"{name}.json.gz"
            full.write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
            audits[name]=dict(name=full.name,sha256=digest(full),cpu_seconds=r.get("cpu_seconds"))
    out=dict(weights=model,audits=audits,cpu_seconds=process_time()-c)
    atom(a.out,out)
    print(json.dumps({"weights":list(model),"audits":list(audits),"cpu_seconds":out["cpu_seconds"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--weights-dir",type=Path,default=Path("checkpoints"))
    p.add_argument("--reports-dir",type=Path,default=Path("reports"))
    p.add_argument("--fits",nargs="+",required=True);p.add_argument("--audits",nargs="+",required=True)
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    execute(a)
