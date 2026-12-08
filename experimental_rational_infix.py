"""Run the opt-in VM-Math learned rational infix equation stack (not the default)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from audit_adaptive_rational_input import load_stack
from expression_eval import Unsupported
from learned_unary_rational import solve_signed
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_unary_rational import SignRole

ROOT=Path(__file__).resolve().parent
STATUS={0:"unique",1:"none",2:"all",-1:"zero_denominator",-2:"invalid_register",
        -3:"overflow",-4:"arithmetic_error",-5:"division_by_zero",-7:"invalid_schema",-8:"invalid_roles"}


def rational(s,n,d):
    a=decode(n[None])[0];b=decode(d[None])[0]
    return [(-a if int(s) else a),b] if b else None


def demo(eq,seed,stack,*,detailed=False,implicit=False):
    names={f"neural-unary-rational-v1-{seed}-step400.npz",
           f"neural-affine-tree-gate-v1-{seed}-step410.npz",
           f"neural-linear-route-v2-{seed}-step400.npz",
           f"neural-four-op-register-v1-{seed}-step380.npz"}
    adjacent=f"neural-math-adjacency-v1-{seed}-step440.npz"
    if implicit:names.add(adjacent)
    listed={}
    for line in (stack/"SHA256SUMS").read_text().splitlines():
        ss,v=line.split(maxsplit=1)
        x=Path(v).name
        if x in names:
            if x in listed:raise ValueError("duplicate checkpoint")
            listed[x]=ss
    if listed.keys()!=names or any(sha256((stack/x).read_bytes()).hexdigest()!=h for x,h in listed.items()):
        raise ValueError("checkpoint hash mismatch")
    unary=f"neural-unary-rational-v1-{seed}-step400.npz"
    state,meta=public_model(stack/unary)
    if meta["seed"]!=seed:raise ValueError("wrong seed")
    role=SignRole().eval();role.load_state_dict(state)
    p,*m=load_stack(stack,seed)
    if implicit:
        from learned_math_adjacency import solve_notation
        from train_math_adjacency import Adjacency
        w,meta=public_model(stack/adjacent)
        if meta["seed"]!=seed or meta["input_unary_sha256"]!=listed[unary]:
            raise ValueError("wrong notation stack")
        model=Adjacency().eval();model.load_state_dict(w)
        z=solve_notation(eq,model.compiled(),p,role.compiled(),*m)
    else:
        z=solve_signed(eq,p,role.compiled(),*m)
    k=z["status"]
    o=dict(experiment="rational-infix-16",stage=z["stage"],status=STATUS.get(k,k),seed=seed,solution=None)
    run=z["result"]
    if run is not None:
        for i,name in enumerate(("left","right")):
            if i<len(run["graphs"]):
                trace=run["graphs"][i]
                if trace["status"]!="ok":o["first_failed_node"]=trace["node"]
                if detailed:
                    o.setdefault("graphs",{})[name]=[
                        {"route":j,"coefficient":rational(s[0],a[0],d[0]),"constant":rational(s[1],a[1],d[1])}
                        for j,(s,a,d) in trace["records"]
                    ]
        if run["solved"] is not None:
            ss,g,a,b,ix,rest=run["solved"]
            o["solution"]=rational(g[0],a[0],b[0]) if ss[0]==0 else None
            o["certificate"]={n:rational(rest[0][0,j],rest[1][0,j],rest[2][0,j]) for j,n in enumerate(("A","B"))}
    if detailed:o["programs"]=z["programs"]
    if "explicit" in z:o["explicit_input"]=z["explicit"]
    return o


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("equation")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=ROOT/"checkpoints");p.add_argument("--trace",action="store_true");p.add_argument("--implicit",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    try:res=demo(a.equation,a.seed,a.stack,detailed=a.trace,implicit=a.implicit)
    except (Unsupported,ValueError) as ex:p.error(str(ex))
    print(json.dumps(res,ensure_ascii=False))
    raise SystemExit(0 if res["status"] in ("unique","none","all") else 1)
