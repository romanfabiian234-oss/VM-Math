"""Freeze the trained pointer compilers and score transfer to a deeper panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

import train_polynomial_pointer_compiler as v
from train_value_support_verifier import atom


def main(a):
    raw=a.fixture.read_bytes()
    if v.sha256(raw).hexdigest()!=a.expect_sha:
        raise ValueError("held panel seal mismatch")
    envelope=json.loads(raw)
    rows=envelope["rows"] if isinstance(envelope,dict) else envelope
    groups=Counter(r["pair"] for r in rows if r["status"]=="ok")
    if len(groups)<12 or any(n!=2 for n in groups.values()) or sum(r["status"]=="refused" for r in rows)<6:
        raise ValueError("insufficient unseen complete pairs or controls")
    reference=json.loads((a.reference/"result.json").read_text())
    meta=reference["config"]; path=a.reference/"checkpoint.pt"
    if (v._sha(path)!=reference["checkpoint_sha256"] or v._sha(Path(v.__file__))!=meta["protocol_sha256"]
            or meta["fixture_sha256"]==a.expect_sha):
        raise ValueError("checkpoint or transfer split does not match contract")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    z=torch.load(path,map_location="cpu",weights_only=True)
    if z["contract"]!=meta or z["step"]!=350:
        raise ValueError("invalid held pointer checkpoint")
    model=v.Compiler(meta["arm"]); model.load_state_dict(z["model"],strict=True)
    t,cpu=perf_counter(),process_time()
    results=v.audit(model.eval(),rows,meta["seed"],a.stack)
    out=dict(config=meta,fixture_sha=a.expect_sha,results=results,cpu_seconds=process_time()-cpu,
             wall_seconds=perf_counter()-t,checkpoint_sha256=reference["checkpoint_sha256"],
             gate=10*results["valid_pairs"]>=9*len(groups) and results["false_accepts"]==0
                  and results["correct_refusals"]==results["expected_refusals"])
    atom(a.out,out)
    print(json.dumps({k:x for k,x in results.items() if k!="rows"}|{"gate":out["gate"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("reference","fixture","out"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    main(p.parse_args())
