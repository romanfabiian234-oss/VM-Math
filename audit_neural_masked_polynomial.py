"""Sealed audit of complete operator-vector proofs; scalar math here is reference-only."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_masked_polynomial import solve_row
from train_value_support_verifier import atom


MASK=re.compile(r"@([0-9])")
PANELS={
    "held":("tests/fixtures/vm_polynomial_masked_observations_held.json","9463aec1211c4a1fe001ea630be7a5d3ef73a460fc313aab4fd9712d6e1b4fb7",4),
    "sparse5":("tests/fixtures/vm_polynomial_masked_observations_sparse5_held.json","050ccc653e9af0809870d520e698baf1e04b65640338e6a7b95dd9407215e6f0",5),
}
OPS=(ast.Add,ast.Sub,ast.Mult)


def interpret(n,x):
    if isinstance(n,ast.Name) and n.id=="x":
        return x
    if isinstance(n,ast.Constant) and type(n.value) is int and 0<=n.value<=30:
        return Q(n.value)
    if not isinstance(n,ast.BinOp) or type(n.op) not in OPS:
        raise ValueError("reference polynomial grammar violation")
    l,r=interpret(n.left,x),interpret(n.right,x)
    return l+r if type(n.op) is ast.Add else l-r if type(n.op) is ast.Sub else l*r


def exact_vectors(row):
    skeleton=row["skeleton"]
    slots=list(map(int,MASK.findall(skeleton)))
    if len(slots)!=len(set(slots)) or sorted(slots)!=list(range(len(slots))) or not 1<=len(slots)<=5:
        raise ValueError("invalid masks in reference equation")
    choices=row["choices"]
    if any(c not in ("+","-","*") for c in choices) or len(set(choices))!=len(choices):
        raise ValueError("invalid choices")
    obs=[(Q(z["x"]),Q(z["y"])) for z in row["observations"]]
    matches=[]
    for ops in product(choices,repeat=len(slots)):
        p=ast.parse(MASK.sub(lambda m:ops[int(m[1])],skeleton),mode="eval").body
        if all(interpret(p,x)==y for x,y in obs):
            matches.append(list(ops))
    return ("none" if not matches else "unique" if len(matches)==1 else "ambiguous"),matches


def load_panel(group):
    path,pin,cap=PANELS[group]
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("masked independent fixture seal mismatch")
    rows=json.loads(raw)["rows"]
    if len({r["id"] for r in rows})!=len(rows) or len(rows)<12:
        raise ValueError("masked benchmark inventory")
    return rows,pin,cap


def smoke_rows():
    return [
        dict(id="toy-unique",skeleton="(x @0 3)",choices=["+","-","*"],status="unique",
             observations=[dict(x="2",y="5"),dict(x="4",y="7")],answers=[["+"]]),
        dict(id="toy-ambiguous",skeleton="((x @0 2) @1 2)",choices=["+","-","*"],status="ambiguous",
             observations=[dict(x="2/4",y="1/2"),dict(x="-3",y="-3")],answers=[["+","-"],["-","+"]]),
        dict(id="toy-none",skeleton="(x @0 1)",choices=["+","-","*"],status="none",
             observations=[dict(x="1",y="5")],answers=[]),
    ]


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    rows,seal,cap=load_panel(a.panel)
    if a.smoke:
        rows=smoke_rows()
        if a.merge_study:
            rows[0]["observations"].append(dict(rows[0]["observations"][0]))
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    methods={
        "packed_reference":dict(method="exhaustive",packed_compare=True),
        "packed_memo":dict(method="memo",packed_compare=True),
    }
    if a.merge_study:
        methods={
            "packed_memo":dict(method="memo",packed_compare=True),
            "packed_equal_reuse":dict(method="memo",packed_compare=True,merge_equal=True),
        }
    elif a.smoke:
        methods["serial_memo"]=dict(method="memo",packed_compare=False)
    order=tuple(methods)
    totals={k:Counter() for k in order}
    records=[]
    t=process_time()
    for i,row in enumerate(rows):
        status,answers=exact_vectors(row)
        if status!=row["status"] or sorted(answers)!=sorted(row["answers"]):
            raise ValueError("independent exact operator labels disagree for "+row["id"])
        here={}
        for label in order[i%len(order):]+order[:i%len(order)]:
            started=perf_counter()
            z=solve_row(row,backend,routes,max_masks=cap,**methods[label])
            seconds=perf_counter()-started
            proof=z["proof"]
            if z["status"]=="refused":
                if z["answers"]:
                    raise ValueError("partial branch result was advertised")
            elif proof["assignments_checked"]!=proof["assignment_count"] or len(z["answers"])!=proof["matched_assignments"]:
                raise ValueError("incomplete or inconsistent proof")
            if len({tuple(x) for x in z["answers"]})!=len(z["answers"]):
                raise ValueError("duplicate operator assignment")
            good=z["status"]==status and sorted(z["answers"])==sorted(answers)
            false_claim=z["status"]!="refused" and not good
            c=totals[label]
            c.update(n=1,exact=good,false_claim=false_claim,refused=z["status"]=="refused",wall_seconds=seconds)
            for k,v in proof.items():
                if type(v) is int:
                    c[k]+=v
            here[label]=dict(status=z["status"],reason=z["reason"],answers=z["answers"],
                             exact=good,proof=proof,seconds=seconds)
        records.append(dict(id=row["id"],family=row.get("family"),status=status,answers=answers,modes=here))
        print(row["id"],status,*(here[k]["status"] for k in order),flush=True)
    parity=all(all((r["modes"][k]["status"],r["modes"][k]["answers"])==
                       (r["modes"][order[0]]["status"],r["modes"][order[0]]["answers"]) for k in order) for r in records)
    gate=parity and all(v["exact"]==len(rows) and v["false_claim"]==0 for v in totals.values())
    if a.merge_study:
        gate=gate and totals["packed_equal_reuse"]["alu_lanes_reused"]>0
        gate=gate and totals["packed_equal_reuse"]["alu_calls"]<totals["packed_memo"]["alu_calls"]
    atom(a.out,dict(seed=a.seed,panel=a.panel,fixture_sha256=seal,smoke=a.smoke,
                    gate=gate,parity=parity,merge_study=a.merge_study,results=totals,details=records,cpu_seconds=process_time()-t))
    if a.smoke and not gate:
        raise ValueError("masked benchmark CLI smoke failed")
    print(json.dumps(dict(gate=gate,parity=parity,results=totals)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=tuple(PANELS),default="held")
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--merge-study",action="store_true")
    audit(p.parse_args())
