"""Opt-in typed matrix CLI using a recurrent learned selector and frozen neural arithmetic."""
import argparse
import json
from pathlib import Path
import re
import sys

import torch

from audit_adaptive_rational_input import load_stack
from learned_scaled_gauss import gauss
from learned_gauss_width_shadow import gauss_receipt
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_signed_register_route import arrays


INTEGER_OR_RATIO=re.compile(r"-?[0-9]{1,10}(?:/[1-9][0-9]{0,9})?\Z",re.ASCII)


def encode_rows(rows,width,*,max_size=6):
    if type(max_size) is not int or not 2<=max_size<=8:raise ValueError("max_size must be an integer from 2 to 8")
    if type(rows) is not list or not 2<=len(rows)<=max_size or type(width) is not int or not 1<=width<=30:
        raise ValueError(f"matrix must contain 2–{max_size} augmented rows, width 1–30 bits")
    size=len(rows)
    c=[]
    for row in rows:
        if type(row) is not list or len(row)!=size+1:raise ValueError("matrix shape must be n × (n+1)")
        for cell in row:
            if type(cell) not in (str,int) or INTEGER_OR_RATIO.fullmatch(str(cell)) is None:
                raise ValueError("only integers and a/b exact strings with positive denominator")
            raw=str(cell).split("/");m=int(raw[0]);d=int(raw[1]) if len(raw)>1 else 1
            if max(abs(m).bit_length(),d.bit_length())>width:raise ValueError("input cannot fit selected bit width")
            c.append((int(m<0),abs(m),d))
    s,num,den,_=arrays(width,[(tuple(c),())])
    return s.reshape(size,size+1),num.reshape(size,size+1,width),den.reshape(size,size+1,width)


def row_text(x):
    s,n,d=x;width=n.shape[-1]
    def dec(bs):return sum(int(b)<<(width-j-1) for j,b in enumerate(bs))
    def one(t,u,v):
        a=dec(u)*(-1 if t else 1);b=dec(v)
        return str(a) if b==1 else f"{a}/{b}"
    return [[one(t,u,v) for t,u,v in zip(a,b,c)] for a,b,c in zip(s,n,d)]


def format_output(z,trace=False):
    final=z["final"]
    out={k:z[k] for k in ("status","rank","augmented_rank","pivot_columns","free_columns","witness","failure","calls","width","promotions")}
    out["matrix"]=row_text(final) if final is not None else None
    out["solution"]=[row[-1] for row in out["matrix"]] if out["status"]=="unique" else None
    if trace:
        out["pivots"]=z["pivots"]
        out["steps"]=[(c,k,i,row_text(x)) for c,k,i,x in z["records"]]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix",nargs="?");p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--width",type=int,default=24)
    p.add_argument("--max-size",type=int,choices=range(2,9),default=6)
    p.add_argument("--receipts",action="store_true",help="reuse exact arithmetic on overflow instead of replaying it")
    p.add_argument("--promote-width",type=int,help="upper limit for retry of a single overflowing operation")
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--weights",type=Path)
    p.add_argument("--trace",action="store_true");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    raw=a.matrix if a.matrix is not None else sys.stdin.read(8193)
    if len(raw)>8192:p.error("input text exceeds 8192 characters")
    if a.promote_width is not None and not a.width<=a.promote_width<=30:p.error("promotion width must be between starting width and 30")
    try:x=encode_rows(json.loads(raw),a.width,max_size=a.max_size)
    except (json.JSONDecodeError,ValueError) as e:p.error(str(e))
    w=a.weights or a.stack/f"neural-pivot-scale-v2-{a.seed}-recurrent-step520.npz"
    st,m=public_model(w)
    if (m.get("seed"),m.get("mode"))!=(a.seed,"recurrent"):p.error("need recurrent pivot checkpoint for requested seed")
    gate=PivotModel().eval();gate.load_state_dict(st)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    select=gate.selector("recurrent")
    if a.receipts:
        m=gauss_receipt(*x,b,ar,select,cap=a.promote_width or a.width,max_size=a.max_size)
    else:
        m=gauss(*x,b,ar,select,promote_to=a.promote_width,max_size=a.max_size)
    print(json.dumps(format_output(m,a.trace)))


if __name__=="__main__":main()
