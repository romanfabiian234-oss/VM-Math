"""Opt-in linear equation certificate using four already-typed terms."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_dmath_integer_router import load_backend
from linear_route_runtime import solve
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_four_op_register import Gate4
from train_linear_route import LinearRoute
from train_signed_register_route import arrays


def demo(stack,route,terms,width):
    if type(width) is not int or not 1<=width<=30:raise ValueError("width must be 1–30")
    if not isinstance(terms,list) or len(terms)!=4:raise ValueError("exactly four typed terms required")
    tag=[];row=[]
    for e in terms:
        if not isinstance(e,list) or len(e)!=4:raise ValueError("term [side, type, signed numerator, positive denominator]")
        side,kind,num,den=e
        if side not in ("left","right") or kind not in ("x","constant") or type(num) is not int or type(den) is not int:
            raise ValueError("invalid term")
        if den<0 or max(abs(num).bit_length(),den.bit_length())>width:raise ValueError("input does not fit")
        tag.append((int(side=="right"),int(kind=="constant")))
        row.append((int(num<0),abs(num),den))
    state,cfg=public_model(route)
    if cfg["version"]!=2:raise ValueError("only the corrected route is supported")
    local=LinearRoute().eval();local.load_state_dict(state)
    p=stack/f"neural-four-op-register-v1-{cfg['seed']}-step380.npz"
    w,gate_meta=public_model(p)
    if sha256(p.read_bytes()).hexdigest()!=cfg["arithmetic_sha256"] or any(sha256((stack/k).read_bytes()).hexdigest()!=sha for k,sha in gate_meta["backend_weights"].items()):
        raise ValueError("different arithmetic stack")
    m=Gate4().eval();m.load_state_dict(w)
    math=load_backend(stack,cfg["seed"])
    s,n,d,_=arrays(width,[(row,())])
    who,state,nr,dr,ptr,r=solve(np.asarray([tag],dtype=np.uint8),s,n,d,*local.compiled(),math,m.compiled())
    status={0:"unique",1:"none",2:"all",-1:"zero_denominator",-2:"invalid_reference_or_op",-3:"overflow",
            -4:"internal_error",-5:"division_by_zero",-7:"invalid_schema",-8:"invalid_roles"}[int(who[0])]
    def number(s,a,b):
        return [(-1 if s else 1)*decode(a[None])[0],decode(b[None])[0]]
    cert={key:number(r[0][0,i],r[1][0,i],r[2][0,i]) for i,key in enumerate(("A","B"))} if who[0]>=0 else None
    return dict(status=status,seed=cfg["seed"],selected_registers=ptr[0].tolist() if who[0]>=0 else None,
                certificate=cert,solution=number(state[0],nr[0],dr[0]) if who[0]==0 else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("route",type=Path);p.add_argument("equation",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--width",type=int,default=16)
    a=p.parse_args()
    try:
        if not 0<a.equation.stat().st_size<=16384:raise ValueError("out of bound file")
        r=demo(a.stack,a.route,json.loads(a.equation.read_text()),a.width)
    except (KeyError,TypeError,ValueError) as e:p.error(str(e))
    print(json.dumps(r))
    raise SystemExit(0 if r["status"] in ("unique","none","all") else 1)
