"""Opt-in explicit ASCII formulas for the learned bounded 2–6 variable solver."""
import argparse
import json
from pathlib import Path
import sys

import torch

from audit_adaptive_rational_input import load_stack
from experimental_scaled_gauss import format_output
from learned_scaled_gauss_raw import equations
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole


def demo(raw,variables,seed,root,width,trace,weights=None,*,max_size=6,promote_to=None,receipts=False):
    names=(f"neural-math-adjacency-v1-{seed}-step440.npz",f"neural-unary-rational-v1-{seed}-step400.npz")
    p,b,ar,gate,*_=load_stack(root,seed)
    adj,unary,sel=Adjacency().eval(),SignRole().eval(),PivotModel().eval()
    for model,file in zip((adj,unary,sel),[*(root/n for n in names),weights or root/f"neural-pivot-scale-v2-{seed}-recurrent-step520.npz"]):
        w,h=public_model(file)
        if h.get("seed")!=seed:raise ValueError("checkpoint seed mismatch")
        if model is sel and h.get("mode")!="recurrent":raise ValueError("need a recurrent pivot checkpoint")
        model.load_state_dict(w)
    v=equations(raw,variables,adj.compiled(),p,unary.compiled(),b,ar,gate,sel.selector("recurrent"),width=width,
                max_size=max_size,promote_to=promote_to,use_receipts=receipts)
    out=dict(status=v["status"],stage=v["stage"])
    if trace:out.update(explicit=v["explicit"],side_graphs=len(v["graph"]))
    if v["system"] is not None:
        z=format_output(v["system"],trace)
        if z["solution"] is not None:z["solution"]=dict(zip(variables,z["solution"]))
        if z["free_columns"] is not None:z["free_variables"]=[variables[i] for i in z["free_columns"]]
        out.update(z)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("equations",nargs="?");p.add_argument("--variables",default="wxyz")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--width",type=int,default=24);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--max-size",type=int,choices=range(2,9),default=6)
    p.add_argument("--promote-width",type=int)
    p.add_argument("--receipts",action="store_true")
    p.add_argument("--trace",action="store_true");p.add_argument("--weights",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    raw=a.equations if a.equations is not None else sys.stdin.read(4097)
    if len(raw)>4096:p.error("text too long")
    try:z=demo(json.loads(raw),a.variables,a.seed,a.stack,a.width,a.trace,a.weights,
               max_size=a.max_size,promote_to=a.promote_width,receipts=a.receipts)
    except (json.JSONDecodeError,ValueError) as e:p.error(str(e))
    print(json.dumps(z))
