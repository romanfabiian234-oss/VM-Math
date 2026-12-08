"""Exploratory rank ceilings for an already evaluated, frozen unit plan panel."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from audit_neural_unit_program_benchmark import load_panel,seal_row,compare_prediction
from exact_units import spec
from neural_unit_program_contract import public_candidates,identity
from train_neural_unit_program_linker import load_linker,score_row
from train_value_support_verifier import atom


def compatible(inventory,program):
    op,l,r,u=identity(program)
    a,b=inventory[l]["quantity"],inventory[r]["quantity"]
    if a is None or b is None or (op=="/" and not b.value):
        return False
    if op in "+-":
        if a.dim!=b.dim:return False
        sig=a.dim
    else:sig=tuple(x+(y if op=="*" else -y) for x,y in zip(a.dim,b.dim,strict=True))
    return sig==spec(u)[0]


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    c=process_time()
    rows=load_panel(a.inputs,a.inputs_sha)
    gold={z["id"]:z for z in load_panel(a.key,a.key_sha)}
    m,meta=load_linker(a.weights)
    modes=("native","legal_guard","legal_force","oracle_op","oracle_target","oracle_sources","oracle_op_target")
    totals=defaultdict(lambda:defaultdict(Counter))
    for row in rows:
        ref=gold[row["id"]];gold_program=identity(ref["program"]);r=seal_row(row)
        inventory=public_candidates(r);z=score_row(m,r)
        picked={"native":z["prediction"]}
        legal=sorted((x for x in z["scores"] if compatible(inventory,x["program"])),
                     key=lambda x:-x["score"])
        picked["legal_force"]=legal[0]["program"] if legal else None
        picked["legal_guard"]=legal[0]["program"] if legal and legal[0]["score"]>=z["none_score"] else None
        if gold_program is not None:
            op,l,r0,target=gold_program
            choices={"oracle_op":lambda p:p[0]==op,
                     "oracle_target":lambda p:p[3]==target,
                     "oracle_sources":lambda p:{p[1],p[2]}=={l,r0},
                     "oracle_op_target":lambda p:p[0]==op and p[3]==target}
            for k,ok in choices.items():
                picked[k]=next((z["program"] for z in legal if ok(identity(z["program"]))),None)
        for mode in modes:
            if mode not in picked:continue
            p=picked[mode]
            g=compare_prediction(r,ref,p)
            vals=dict(rows=1,supported=gold_program is not None,hit=g["full"],
                      hit_supported=g["full"] and gold_program is not None,false_accept=g["false_accept"],
                      wrong_sources=g["changed_source"],refusal=p is None)
            for family in ("total",ref["family"]):totals[family][mode].update(vals)
    atom(a.out,dict(results=totals,config=meta,gate=True,cpu_seconds=process_time()-c,
                    weight_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                    caveat="Exploratory frozen scores, oracle metrics are not model performance."))
    print(json.dumps(totals["total"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","key","weights","out"):p.add_argument("--"+key,required=True,type=Path)
    for key in ("inputs-sha","key-sha"):p.add_argument("--"+key,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
