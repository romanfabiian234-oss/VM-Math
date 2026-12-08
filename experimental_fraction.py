"""Opt-in exact-bits fraction reduction with a pair of matching learned archives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from discrete_fraction_runtime import reduce
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells


def show_model_result(cells,gate,left,right):
    if not all(re.fullmatch(r"[01]{1,64}",x) for x in (left,right)):
        raise ValueError("use 1 to 64 binary digits for each operand")
    state,info=public_model(cells)
    gs,meta=public_model(gate)
    if info["seed"]!=meta["seed"] or meta["gcd_weights_sha256"]!=sha256(cells.read_bytes()).hexdigest():
        raise ValueError("gate and GCD weights are not a verified pair")
    m=Cells().eval();m.load_state_dict(state)
    g=Gate().eval();g.load_state_dict(gs)
    width=max(len(left),len(right))
    n,d=(np.asarray([[int(v) for v in x.zfill(width)]],dtype=np.uint8) for x in (left,right))
    a,b,s,_=reduce(n,d,m.compiled(),g.compiled())
    status={1:"ok",-1:"zero_denominator",-2:"invalid_internal"}[int(s[0])]
    def bits(z):
        return "".join(map(str,z[0])).lstrip("0") or "0"
    return dict(status=status,numerator_bits=bits(a) if status=="ok" else None,
                denominator_bits=bits(b) if status=="ok" else None,seed=meta["seed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gcd_checkpoint",type=Path);p.add_argument("division_gate",type=Path)
    p.add_argument("numerator_bits");p.add_argument("denominator_bits")
    a=p.parse_args()
    try:
        r=show_model_result(a.gcd_checkpoint,a.division_gate,a.numerator_bits,a.denominator_bits)
    except ValueError as err:
        p.error(str(err))
    print(json.dumps(r))
    raise SystemExit(0 if r["status"]=="ok" else 1)
