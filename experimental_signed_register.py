"""Opt-in signed fraction register program with checked width and archive lineage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_dmath_integer_router import load_backend
from portable_optimizer import public_model
from signed_register_runtime import execute_registers
from train_discrete_gcd import decode
from train_signed_register_route import Route,arrays


def demo(stack,route,program,width):
    if type(width) is not int or not 1<=width<=30:raise ValueError("register width must be 1 to 30")
    inp=program["inputs"];steps=program["instructions"]
    if not isinstance(inp,list) or not 1<=len(inp)<=8 or not isinstance(steps,list) or not 1<=len(steps)<=12:
        raise ValueError("expected 1–8 registers and 1–12 instructions")
    if any(not isinstance(p,list) or len(p)!=2 or any(type(x) is not int for x in p) for p in inp):
        raise ValueError("each register is [signed numerator, nonnegative denominator]")
    if any(p[1]<0 or max(abs(p[0]).bit_length(),p[1].bit_length())>width for p in inp):
        raise ValueError("input components out of width")
    if any(not isinstance(q,list) or len(q)!=3 or type(q[0]) is not str or
           any(type(k) is not int or not -32768<=k<=32767 for k in q[1:]) for q in steps):
        raise ValueError("each instruction is [op, left_index, right_index]")
    state,meta=public_model(route)
    m=Route().eval();m.load_state_dict(state)
    for k,sha in meta["backend_weights"].items():
        if "/" in k or Path(k).name!=k or sha256((stack/k).read_bytes()).hexdigest()!=sha:
            raise ValueError("different subject weights")
    backend=load_backend(stack,meta["seed"])
    r=tuple((int(n<0),abs(n),d) for n,d in inp)
    p=tuple(({"add":0,"subtract":1}.get(op,2),l,t) for op,l,t in steps)
    out=execute_registers(*arrays(width,[(r,p)]),backend,m.compiled(),trace=True)
    s,x,y,status,first,trace=out
    code=int(status[0]); reason={1:"ok",-1:"zero_denominator",-2:"invalid_reference_or_op",-3:"register_overflow",-4:"internal_error"}[code]
    return dict(status=reason,seed=meta["seed"],first_invalid_step=int(first[0]) if first[0]>=0 else None,
                result=[(-1 if s[0] else 1)*decode(x)[0],decode(y)[0]] if code==1 else None,
                completed_steps=len(trace))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("route",type=Path);p.add_argument("plan",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--width",type=int,default=30)
    a=p.parse_args()
    try:
        if not 0<a.plan.stat().st_size<=65536:raise ValueError("plan file size invalid")
        result=demo(a.stack,a.route,json.loads(a.plan.read_text()),a.width)
    except (ValueError,KeyError,TypeError) as e:p.error(str(e))
    print(json.dumps(result))
    raise SystemExit(0 if result["status"]=="ok" else 1)
