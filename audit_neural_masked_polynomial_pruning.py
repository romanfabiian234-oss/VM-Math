"""Full-set exact proof after observed-contradiction pruning, on sealed cases."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_masked_polynomial import exact_vectors,load_panel,smoke_rows
from experimental_neural_masked_polynomial import solve_row
from learned_masked_polynomial_witness import complete_after_pruning
from train_value_support_verifier import atom


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    rows,seal,cap=load_panel(a.panel)
    if a.smoke:
        rows=smoke_rows()
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    modes=("full_memo","pruned")
    totals={m:Counter() for m in modes}
    detail=[]
    t=process_time()
    for i,r in enumerate(rows):
        gold,answers=exact_vectors(r)
        if (gold,sorted(answers))!=(r["status"],sorted(r["answers"])):
            raise ValueError("independent exact label discrepancy")
        k=len(re.findall(r"@[0-9]",r["skeleton"])); order=list(product(r["choices"],repeat=k))
        detail_row={}
        for mode in modes[i%2:]+modes[:i%2]:
            start=perf_counter()
            if mode=="full_memo":
                z=solve_row(r,backend,routes,method="memo",packed_compare=True,max_masks=cap)
            else:
                z=complete_after_pruning(r,backend,routes,order,batch_size=243,max_masks=cap)
            seconds=perf_counter()-start
            pr=z["proof"]; out=z["answers"]
            branches=pr.get("assignments_checked",pr.get("branches_checked"))
            if z["status"]=="refused":
                if out:
                    raise ValueError("leaking partial mathematical answer")
            elif branches!=len(order):
                raise ValueError("incomplete assignment accounting")
            if len({tuple(x) for x in out})!=len(out):
                raise ValueError("lost distinct assignment provenance")
            hit=z["status"]==gold and sorted(out)==sorted(answers)
            false_claim=not hit and z["status"]!="refused"
            totals[mode].update(n=1,exact=hit,false_claim=false_claim,refused=z["status"]=="refused",
                                wall_seconds=seconds,assignments_tested=branches)
            for key,v in pr.items():
                if type(v) is int:
                    totals[mode][key]+=v
            detail_row[mode]=dict(status=z["status"],answers=out,reason=z["reason"],exact=hit,seconds=seconds,proof=pr)
        print(r["id"],gold,*(detail_row[m]["status"] for m in modes),flush=True)
        detail.append(dict(id=r["id"],gold=gold,answers=answers,modes=detail_row))
    parity=all((d["modes"]["full_memo"]["status"],d["modes"]["full_memo"]["answers"])==
                (d["modes"]["pruned"]["status"],d["modes"]["pruned"]["answers"]) for d in detail)
    gate=parity and all(x["exact"]==len(rows) for x in totals.values())
    atom(a.out,dict(seed=a.seed,panel=a.panel,fixture_sha256=seal,parity=parity,gate=gate,
                    smoke=a.smoke,results=totals,details=detail,cpu_seconds=process_time()-t))
    if a.smoke and not gate:
        raise ValueError("complete-after-pruning synthetic check failed")
    print(json.dumps(dict(gate=gate,parity=parity,results=totals)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("held","sparse5"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())
