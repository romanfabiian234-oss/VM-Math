"""Compare opt-in arithmetic precision execution on an exact typed matrix."""
import argparse
import json
from pathlib import Path
import sys

import torch

from audit_adaptive_rational_input import load_stack
from experimental_scaled_gauss import encode_rows,format_output
from learned_gauss_width_shadow import gauss_receipt,gauss_shadow,gauss_shadow_receipt
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import unit_first
from width_shadow_certificate import verify_shadow


def demo(matrix,policy,seed,root,width,cap,trace,proof):
    if not 1<=width<=cap<=30:raise ValueError("precision must satisfy 1 <= width <= cap <= 30")
    x=encode_rows(matrix,width);_,b,a,*_=load_stack(root,seed)
    if policy=="reactive":z=gauss(*x,b,a,unit_first,promote_to=cap)
    elif policy=="shadow":z=gauss_shadow(*x,b,a,unit_first,cap=cap)
    elif policy=="receipt":z=gauss_receipt(*x,b,a,unit_first,cap=cap)
    elif policy=="local_receipt":z=gauss_shadow_receipt(*x,b,a,unit_first,cap=cap)
    else:raise ValueError("unknown precision policy")
    q=format_output(z,trace);q["policy"]=policy
    q["local_width_events"]=z.get("shadow_events",[])
    q["receipt_events"]=z.get("receipt_events",[])
    if proof:q["certificate"]=verify_shadow(x,z,cap) if policy in ("shadow","local_receipt") else verify(x,z)
    return q


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("matrix",nargs="?")
    p.add_argument("--policy",choices=("reactive","shadow","receipt","local_receipt"),default="reactive")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--width",type=int,default=24);p.add_argument("--cap",type=int,default=30)
    p.add_argument("--trace",action="store_true");p.add_argument("--verify",action="store_true")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    raw=a.matrix if a.matrix is not None else sys.stdin.read(8193)
    if len(raw)>8192:p.error("input matrix too long")
    try:q=demo(json.loads(raw),a.policy,a.seed,a.stack,a.width,a.cap,a.trace,a.verify)
    except ValueError as e:p.error(str(e))
    print(json.dumps(q))
