"""Opt-in only: find a typed two/three-step rational register program."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_dmath_integer_router import load_backend
from discrete_fraction_runtime import reduce
from portable_optimizer import public_model
from rational_bidir_depth3 import search3
from rational_bidir_search import search,key
from train_four_op_register import Gate4
from train_signed_register_route import arrays

NAMES=("add","subtract","multiply","divide")


def demo(stack,route,record,depth,width):
    if depth not in (2,3) or type(width) is not int or not 1<=width<=30:
        raise ValueError("choose depth 2 or 3, width 1–30")
    if not isinstance(record.get("inputs"),list) or len(record["inputs"])!=3:
        raise ValueError("need exactly three input pairs and target")
    values=record["inputs"]+[record.get("goal")]
    if any(not isinstance(v,list) or len(v)!=2 or any(type(a) is not int for a in v) for v in values):
        raise ValueError("each rational is [signed numerator, positive denominator]")
    if any(d<=0 or max(abs(n).bit_length(),d.bit_length())>width for n,d in values):
        raise ValueError("input rational exceeds encoding or has bad denominator")
    state,meta=public_model(route);model=Gate4().eval();model.load_state_dict(state)
    for p,h in meta["backend_weights"].items():
        if "/" in p or Path(p).name!=p or sha256((stack/p).read_bytes()).hexdigest()!=h:raise ValueError("wrong arithmetic weights")
    backend=load_backend(stack,meta["seed"])
    s,n,d,_=arrays(width,[([(int(a<0),abs(a),b) for a,b in values],())])
    # Validation is through the same learned reduction: require canonical input.
    original_n=n.reshape(-1,width);original_d=d.reshape(-1,width)
    nn,dd,ok,_=reduce(original_n,original_d,backend[0],backend[1])
    if not (ok==1).all() or not np.array_equal(nn,original_n) or not np.array_equal(dd,original_d):
        raise ValueError("all input values and goal must be reduced first")
    if (n==0).all(2).any():
        return dict(status="outside_nonzero_scope",depth=depth,program=None,attempted_instructions=0)
    g=key(s[0,3],n[0,3],d[0,3])
    if any(key(s[0,i],n[0,i],d[0,i])==g for i in range(3)):
        return dict(status="already_shorter",depth=depth,program=None,attempted_instructions=0)
    row=(search if depth==2 else search3)(s,n,d,backend,model.compiled())[0]
    ordered=[(NAMES[op],l,r) for op,l,r in row["plan"]] if row["plan"] is not None else None
    # Validation of input representation is distinct from search's own accounting.
    return dict(status=row["status"],depth=depth,program=ordered,
                attempted_instructions=row.get("attempted_instructions",row.get("checked_instructions",0)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("four_op_checkpoint",type=Path);p.add_argument("problem",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--depth",choices=(2,3),type=int,required=True)
    p.add_argument("--width",type=int,default=16)
    a=p.parse_args()
    try:
        if not 0<a.problem.stat().st_size<=16384:raise ValueError("wrong example file size")
        r=demo(a.stack,a.four_op_checkpoint,json.loads(a.problem.read_text()),a.depth,a.width)
    except (KeyError,TypeError,ValueError) as e:p.error(str(e))
    print(json.dumps(r))
    raise SystemExit(0 if r["status"]=="verified" else 1)
