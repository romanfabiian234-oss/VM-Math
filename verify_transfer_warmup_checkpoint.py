"""Round-trip warmup training state, including embedding-phase provenance."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import torch

from portable_optimizer import dump,restore
from verify_neural_event_edge_checkpoints import same


def run(a):
    c=process_time()
    torch.set_num_threads(a.threads)
    w=a.fit/"weights.npz"; native=a.fit/"resume.pt"
    a.out.parent.mkdir(parents=True,exist_ok=True)
    opt=a.out.parent/"adam.npz"
    baseline=torch.load(native,map_location="cpu",weights_only=True)
    dump(native,w,opt)
    with TemporaryDirectory(dir=a.out.parent) as t:
        recovered=Path(t)/"recovered.pt"
        restore(w,opt,recovered)
        other=torch.load(recovered,map_location="cpu",weights_only=True)
    proof=same(baseline,other) and baseline.get("warmup_metrics",{}).get("steps")==1200
    z=dict(results=dict(exact=proof,step=other["step"],
                        optimizer_sha256=sha256(opt.read_bytes()).hexdigest(),
                        weights_sha256=sha256(w.read_bytes()).hexdigest(),
                        preserved_rng="rng" in other, preserved_warmup_metrics="warmup_metrics" in other),
           gate=proof,cpu_seconds=process_time()-c)
    a.out.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
    if not proof:raise SystemExit(1)
    print(json.dumps(z))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
