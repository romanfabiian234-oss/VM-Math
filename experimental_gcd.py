"""Opt-in binary GCD demo: accepts bit strings and returns bit string plus steps."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from discrete_gcd_runtime import execute
from portable_optimizer import public_model
from train_discrete_gcd import Cells


def demo(path,left,right):
    if not all(re.fullmatch(r"[01]{1,64}",x) for x in (left,right)):
        raise ValueError("use at most 64 binary digits per input")
    width=max(len(left),len(right))
    l,r=(np.asarray([[int(c) for c in x.zfill(width)]],dtype=np.uint8) for x in (left,right))
    m=Cells().eval()
    w,meta=public_model(path)
    m.load_state_dict(w)
    y,state,trace=execute(l,r,m.compiled(),trace=True)
    code=int(state[0])
    return dict(status="ok" if code==1 else "invalid_borrow" if code==-1 else "step_cap",
                result_bits=("".join(map(str,y[0])).lstrip("0") or "0") if code==1 else None,
                steps=len(trace),model_seed=meta["seed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("left_bits")
    p.add_argument("right_bits")
    a=p.parse_args()
    try:
        v=demo(a.checkpoint,a.left_bits,a.right_bits)
    except ValueError as ex:
        p.error(str(ex))
    print(json.dumps(v))
    raise SystemExit(0 if v["status"]=="ok" else 1)
