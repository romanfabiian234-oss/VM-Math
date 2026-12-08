"""Separate actual widened-policy completion from unrealized portfolio unions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

VALID={"unique","none","infinite"}


def check(fixed_path,step_path):
    fixed=json.loads(fixed_path.read_text());rp=step_path.read_bytes();step=json.loads(rp)
    if (step["seal"],step["seed"],step["weights_sha256"],step["audit_sha256"])!=(
        fixed["seal"],fixed["seed"],fixed["weights_sha256"],sha256(fixed_path.read_bytes()).hexdigest()):
        raise ValueError("not paired fixed and adaptive evidence")
    wider={x["id"]:x["policies"] for x in step["details"]}
    out=Counter();path={};parents={}
    modes=("unit_first","height","learned")
    for j in fixed["details"]:
        i=j["id"];rr={};parents.setdefault(i.removesuffix("/perm"),[]).append(i)
        for k in modes:
            q=j["policies"][k];r=wider.get(i,{}).get(k);n=int(q["complete"])
            if r and q["status"]!="overflow":raise ValueError("widened evidence outside overflow subset")
            ok=bool(r and r["status"] in VALID and r["same_prefix"] and r["verified"])
            out[k+"_fixed"]+=n
            out[k+"_adaptive"]+=int(n or ok)
            out[k+"_widened_attempted"]+=int(r is not None)
            out[k+"_widened_rescued"]+=int(ok)
            rr[k]=bool(n or ok)
        path[i]=rr
        out["hypothetical_height_then_learned"]+=int(rr["height"] or rr["learned"])
        out["hypothetical_extra_after_height"]+=int(not rr["height"] and rr["learned"])
        out["height_only_solved"]+=int(rr["height"] and not rr["learned"])
    for g,ids in parents.items():
        if len(ids)!=2:raise ValueError("unpaired source topology")
        for q in modes:out[q+"_adaptive_parent_both"]+=int(all(path[k][q] for k in ids))
    return dict(seed=fixed["seed"],n=len(path),cohort_seal=fixed["seal"],counts=out,
        note="Portfolio unions are arithmetic over measured independent branches, not a timed executable fall-back.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed",type=Path,required=True,nargs=2);p.add_argument("--step",type=Path,required=True,nargs=2)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    x=[check(f,r) for f,r in zip(a.fixed,a.step)]
    tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2)+"\n");tmp.replace(a.out)
    print(json.dumps(x))
