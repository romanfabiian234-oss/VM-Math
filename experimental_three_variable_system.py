"""Run the opt-in learned x/y/z system, separate from the default VM-Math model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from audit_adaptive_rational_input import load_stack
from experimental_rational_infix import rational
from learned_three_variable_input import equations
from portable_optimizer import public_model
from train_gauss_three import GaussGates
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole

ROOT=Path(__file__).resolve().parent
STATUS={0:"unique",1:"none",2:"rank_one",3:"rank_two",4:"all_space"}


def demo(raw,seed,root,*,trace=False):
    names=(f"neural-math-adjacency-v1-{seed}-step440.npz",f"neural-unary-rational-v1-{seed}-step400.npz",
           f"neural-gauss-three-v1-unit_first-{seed}-step520.npz",f"neural-four-op-register-v1-{seed}-step380.npz",
           f"neural-affine-tree-gate-v1-{seed}-step410.npz")
    expected={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        s,p=line.split(maxsplit=1);k=Path(p).name
        if k in names:
            if k in expected:raise ValueError("duplicate checksum")
            expected[k]=s
    if set(expected)!=set(names) or any(sha256((root/k).read_bytes()).hexdigest()!=s for k,s in expected.items()):
        raise ValueError("checkpoint checksum mismatch")
    a,u,m=Adjacency().eval(),SignRole().eval(),GaussGates().eval()
    for path,model in zip(names,(a,u,m)):
        w,c=public_model(root/path)
        if c["seed"]!=seed:raise ValueError("incorrect checkpoint")
        model.load_state_dict(w)
    p,b,ar,gate,*_=load_stack(root,seed)
    z=equations(raw,a.compiled(),p,u.compiled(),b,ar,gate,*m.compiled())
    d=dict(stage=z["stage"],status=STATUS.get(z["status"],z["status"]))
    sy=z["system"]
    if trace:
        d["explicit_equations"]=z["explicit"];d["visited_side_graphs"]=len(z["graph"])
    if sy is not None:
        g=sy["trace"];d["branch"]=sy["branch"];d["pivots"]=[c for c,k in g["pivots"] if k!=3]
        if g["witness"] is not None:d["inconsistency_witness_row"]=g["witness"]
        if g["failure"] is not None:d["first_failure"]=g["failure"]
        if g["final"] is not None:
            s,n,q=g["final"]
            rr=[[rational(a,b,c) for a,b,c in zip(v,w,zz)] for v,w,zz in zip(s,n,q)]
            if z["status"]==0:d["solution"]={key:row[-1] for key,row in zip("xyz",rr)}
            elif z["status"] in (2,3,4):d["free_variables"]=[x for j,x in enumerate("xyz") if j not in d["pivots"]]
            if trace:d["reduced_rows"]=rr
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("equations")
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--stack",type=Path,default=ROOT/"checkpoints")
    p.add_argument("--trace",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not 0<len(a.equations)<=2048:p.error("system bound")
    try:q=demo(json.loads(a.equations),a.seed,a.stack,trace=a.trace)
    except ValueError as e:p.error(str(e))
    print(json.dumps(q))
    raise SystemExit(0 if q["status"] in STATUS.values() else 1)
