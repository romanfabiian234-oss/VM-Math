"""Opt-in learned add/sub for two nonnegative fractions encoded in bits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from discrete_rational_runtime import rational
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells
from train_discrete_rational import Local


def demo(cells,gate,local,u,v,x,y,operation):
    vals=(u,v,x,y)
    if not all(re.fullmatch(r"[01]{1,30}",z) for z in vals):
        raise ValueError("use 1 to 30 bits per operand")
    if operation not in ("add","subtract"):
        raise ValueError("choose add or subtract")
    w=max(map(len,vals))
    inputs=[np.asarray([[int(t) for t in z.zfill(w)]],dtype=np.uint8) for z in vals]
    state,r=public_model(cells);gr,g=public_model(gate);lr,m=public_model(local)
    h=lambda z:sha256(z.read_bytes()).hexdigest()
    if r["seed"]!=g["seed"] or r["seed"]!=m["seed"] or h(cells)!=g["gcd_weights_sha256"] or h(cells)!=m["gcd_weights_sha256"] or h(gate)!=m["division_gate_sha256"]:
        raise ValueError("incompatible learned stack")
    gm=Cells().eval();gm.load_state_dict(state)
    dm=Gate().eval();dm.load_state_dict(gr)
    lm=Local().eval();lm.load_state_dict(lr)
    s,n,d,k,_=rational(*inputs,np.asarray([operation=="subtract"],dtype=np.uint8),
                       gm.compiled(),dm.compiled(),*lm.compile())
    code=int(k[0])
    status={1:"ok",-1:"zero_denominator",-2:"invalid_internal"}[code]
    fmt=lambda z:"".join(map(str,z[0])).lstrip("0") or "0"
    return dict(status=status,negative=bool(s[0]) if code==1 else None,
                numerator_bits=fmt(n) if code==1 else None,denominator_bits=fmt(d) if code==1 else None,
                seed=r["seed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells",type=Path);p.add_argument("gate",type=Path);p.add_argument("local",type=Path)
    p.add_argument("left_num");p.add_argument("left_den");p.add_argument("right_num");p.add_argument("right_den")
    p.add_argument("operation",choices=("add","subtract"))
    a=p.parse_args()
    try:
        r=demo(a.cells,a.gate,a.local,a.left_num,a.left_den,a.right_num,a.right_den,a.operation)
    except ValueError as e:p.error(str(e))
    print(json.dumps(r))
    raise SystemExit(0 if r["status"]=="ok" else 1)
