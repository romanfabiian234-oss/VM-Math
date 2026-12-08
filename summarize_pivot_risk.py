"""Small reproducible paired readout from sealed executable pivot reports."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path


def summary(raw):
    d=json.loads(raw);rows=d["details"]
    out=dict(training_seed=d["training_seed"],arithmetic_seed=d["seed"],
        arm=d["training_arm"],n=len(rows),by_policy=d["counts"],by_family={},
        parents_both={},gains_losses={},seal=d["seal"],evidence_sha256=sha256(raw).hexdigest())
    grouped=defaultdict(lambda:defaultdict(Counter))
    parents=defaultdict(list)
    for r in rows:
        key=r["id"].removesuffix("/perm");parents[key].append(r)
        for k,p in r["policies"].items():
            q=grouped[r["family"]][k]
            q["n"]+=1
            q["complete"]+=int(p["complete"])
            q[p["status"]]+=1
            q["uncertified_completed"]+=int(p["status"] in {"unique","none","infinite"} and not p["verified"])
    if any(len(x)!=2 or {r["id"] for r in x}!={k,k+"/perm"} for k,x in parents.items()):
        raise ValueError("missing sealed row-permutation evidence")
    names=tuple(rows[0]["policies"])
    matched=defaultdict(Counter)
    starts=Counter()
    for k,v in parents.items():
        for mode in names:
            n=sum(r["policies"][mode]["complete"] for r in v)
            matched[mode][n]+=1
    for mode in ("unit_first","height"):
        parent=Counter()
        for k,z in parents.items():
            a=all(r["policies"]["learned"]["complete"] for r in z)
            b=all(r["policies"][mode]["complete"] for r in z)
            if a!=b:parent["parent_pair_gains" if a else "parent_pair_losses"]+=1
        case=Counter()
        for r in rows:
            a=r["policies"]["learned"]["complete"];b=r["policies"][mode]["complete"]
            if a!=b:case["row_gains" if a else "row_losses"]+=1
            if a and b:
                case["both_complete"]+=1
                case["learned_joint_calls"]+=r["policies"]["learned"]["calls"]
                case["control_joint_calls"]+=r["policies"][mode]["calls"]
            case["verified_controls"]+=int(r["policies"]["learned"]["verified"] and r["policies"][mode]["verified"])
        out["gains_losses"][mode]=dict(**parent,**case)
    out["parents_both"]={k:dict(h) for k,h in matched.items()}
    out["by_family"]={k:{m:dict(q) for m,q in v.items()} for k,v in grouped.items()}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+");p.add_argument("--out",type=Path);a=p.parse_args()
    q=[summary(x.read_bytes()) for x in a.paths]
    if len({t["seal"] for t in q})!=1:raise ValueError("mixed held cohorts")
    text=json.dumps(q,indent=2,allow_nan=False)+"\n"
    if a.out:
        tmp=a.out.with_suffix(".tmp");tmp.write_text(text);tmp.replace(a.out)
    else:print(text,end="")
