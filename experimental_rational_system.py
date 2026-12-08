"""Opt-in typed two-equation demo; e.g. pass '[[1,1,5],[1,-1,1]]'."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from audit_adaptive_rational_input import load_stack
from discrete_linear_system import jvp
from experimental_rational_infix import rational
from portable_optimizer import public_model
from train_discrete_linear_system import SystemGates
from train_signed_register_route import arrays

ROOT=Path(__file__).resolve().parent


def encode(row):
    if not isinstance(row,list) or len(row)!=2 or any(not isinstance(x,list) or len(x)!=3 for x in row):
        raise ValueError("expected [[a,b,c],[d,e,f]]")
    q=[]
    for v in row[0]+row[1]:
        if type(v) is int:a,b=v,1
        elif isinstance(v,list) and len(v)==2 and all(type(y) is int for y in v):a,b=v
        else:raise ValueError("each coefficient must be an integer or [numerator, denominator]")
        if b<0 or max(abs(a).bit_length(),b.bit_length())>16:raise ValueError("coefficients must fit signed 16-bit-magnitude registers")
        q.append((int(a<0),abs(a),b))
    return q


def demo(row,seed,stack):
    q=encode(row)
    names={f"neural-discrete-system-v1-{seed}-step420.npz",f"neural-four-op-register-v1-{seed}-step380.npz"}
    expected={}
    for line in (stack/"SHA256SUMS").read_text().splitlines():
        h,n=line.split(maxsplit=1);n=Path(n).name
        if n in names:
            if n in expected:raise ValueError("duplicate checkpoint manifest entry")
            expected[n]=h
    if expected.keys()!=names or any(sha256((stack/k).read_bytes()).hexdigest()!=v for k,v in expected.items()):
        raise ValueError("checkpoint checksum mismatch")
    m=SystemGates().eval()
    w,g=public_model(stack/f"neural-discrete-system-v1-{seed}-step420.npz")
    if g["seed"]!=seed:raise ValueError("wrong seed")
    m.load_state_dict(w)
    _,t,a,*_=load_stack(stack,seed)
    x,n,d,_=arrays(16,[(tuple(q),())])
    j=jvp(x[0],n[0],d[0],t,a,*m.compiled())
    def v(t):return [rational(s,n,d) for s,n,d in zip(*t)] if t is not None else None
    k=j["status"];result=dict(status={0:"unique",1:"none",2:"line",3:"plane"}.get(k,k),stage=j["stage"],minors=v(j["minors"]))
    if k==0:result["solution"]=dict(zip(("x","y"),v(j["value"])))
    if k==2:
        b=j["pivot"]%2
        p1,p2=(("y","x") if b else ("x","y"))
        coeff,rhs=v(j["value"])
        result["line"]=dict(pivot_variable=p1,free_variable=p2,free_coefficient=coeff,right_hand_side=rhs)
    if "first_failure" in j:result["first_failure"]=j["first_failure"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("matrix")
    p.add_argument("--stack",type=Path,default=ROOT/"checkpoints")
    p.add_argument("--seed",type=int,choices=(37,83),default=37);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    try:
        if not 0<len(a.matrix)<=2048:raise ValueError("input bound")
        out=demo(json.loads(a.matrix),a.seed,a.stack)
    except ValueError as ex:p.error(str(ex))
    print(json.dumps(out))
    raise SystemExit(0 if out["status"] in ("unique","none","line","plane") else 1)
