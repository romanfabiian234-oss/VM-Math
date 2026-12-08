"""Opt-in four-operation fraction register execution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_dmath_integer_router import load_backend
from four_op_register_runtime import execute
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_four_op_register import Gate4
from train_signed_register_route import arrays

NAMES={"add":0,"subtract":1,"multiply":2,"divide":3}


def demo(stack,local,record,width):
    if type(width) is not int or not 1<=width<=30:raise ValueError("specify a register width from 1–30")
    init=record["inputs"];program=record["instructions"]
    if not isinstance(init,list) or not 1<=len(init)<=8 or not isinstance(program,list) or not 1<=len(program)<=12:
        raise ValueError("need 1–8 inputs and 1–12 instructions")
    if any(not isinstance(v,list) or len(v)!=2 or any(type(x) is not int for x in v) for v in init):
        raise ValueError("inputs are [signed numerator, nonnegative denominator]")
    if any(d<0 or max(abs(n).bit_length(),d.bit_length())>width for n,d in init):
        raise ValueError("input width or sign out of scope")
    if any(not isinstance(p,list) or len(p)!=3 or type(p[0]) is not str or any(
       type(x) is not int or not -32768<=x<=32767 for x in p[1:]) for p in program):
        raise ValueError("instructions are [operation, lhs index, rhs index]")
    weights,contract=public_model(local);gate=Gate4().eval();gate.load_state_dict(weights)
    for k,v in contract["backend_weights"].items():
        if "/" in k or Path(k).name!=k or sha256((stack/k).read_bytes()).hexdigest()!=v:raise ValueError("incompatible stack")
    b=load_backend(stack,contract["seed"])
    one=(tuple((int(n<0),abs(n),d) for n,d in init),tuple((NAMES.get(op,4),l,r) for op,l,r in program))
    signs,num,den,code,first,rows=execute(*arrays(width,[one]),b,gate.compiled(),trace=True)
    status={1:"ok",-1:"zero_denominator",-2:"invalid_reference_or_op",-3:"register_overflow",-4:"internal_error",-5:"division_by_zero"}[int(code[0])]
    return dict(status=status,seed=contract["seed"],first_invalid_step=int(first[0]) if first[0]>=0 else None,
                result=[(-1 if signs[0] else 1)*decode(num)[0],decode(den)[0]] if status=="ok" else None,
                completed_steps=len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("route",type=Path);p.add_argument("plan",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--width",type=int,default=30)
    a=p.parse_args()
    try:
        if not 0<a.plan.stat().st_size<=65536:raise ValueError("out of file size bound")
        q=demo(a.stack,a.route,json.loads(a.plan.read_text()),a.width)
    except (KeyError,ValueError,TypeError) as ex:p.error(str(ex))
    print(json.dumps(q))
    raise SystemExit(0 if q["status"]=="ok" else 1)
