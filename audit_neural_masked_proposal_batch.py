"""Compare complete proof, batched candidate proposals, and a labelled timing ceiling."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_masked_polynomial import exact_vectors,load_panel,smoke_rows
from audit_neural_masked_witness_ranker import Prior,context
from experimental_neural_masked_polynomial import solve_row,verify_masked_proposals
from learned_masked_polynomial_witness import complete_after_pruning
from learned_masked_polynomial_two_pass import complete_two_pass
from train_neural_masked_polynomial_ranker import load_ranker,rank_candidates
from train_value_support_verifier import atom
from vm_masked_polynomial_training_data import training_rows


COUNTS=("alu_calls","dispatch_calls","comparison_products","comparison_product_dispatches",
        "assignments_checked","branches_checked","memo_hits")


def work(proof):
    return {k:int(proof.get(k,0)) for k in COUNTS}


def witness_status(z,legal):
    vals=[tuple(x) for x in z["answers"]]
    if len(set(vals))!=len(vals) or not set(vals)<=legal:
        raise ValueError("witness outside or duplicated within verified candidate domain")
    if z["status"]=="refused":
        if vals:
            raise ValueError("refusal exposed a partial witness")
        return "refused",None
    return ("witness",vals[0]) if vals else ("none",None)


def proposals(row,backend,routes,order,prefix,cap):
    legal={tuple(x) for x in order}
    top=[tuple(x) for x in prefix]
    if len(top)!=len(set(top)) or not set(top)<=legal or len(top)>8:
        raise ValueError("proposal inventory must be a distinct verified-domain subset")
    suffix=[tuple(x) for x in order if tuple(x) not in set(top)]
    if set(top)&set(suffix) or len(top)+len(suffix)!=len(legal):
        raise ValueError("proposal proof partition not exhaustive")
    total=Counter();tiers=[]
    for label,options in (("probe",top),("fallback",suffix)):
        if not options:continue
        r=verify_masked_proposals(row,backend,routes,options,max_masks=cap)
        poss=set(options)
        status,witness=witness_status(r,poss)
        counts=work(r["proof"]);total.update(counts)
        if r["status"] not in ("checked","refused"):
            raise ValueError("subset claimed more than verification")
        if r["status"]=="checked" and counts["assignments_checked"]!=len(options):
            raise ValueError("subset proof incomplete")
        tiers.append(dict(name=label,proposed=len(options),status=r["status"],**counts))
        if status=="refused":
            return "refused",None,dict(total),tiers
        if witness is not None:
            return "witness",witness,dict(total),tiers
    if total["assignments_checked"]!=len(legal):
        raise ValueError("no witness without full coverage")
    return "none",None,dict(total),tiers


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    rows,seal,cap=load_panel(a.panel)
    if a.smoke:
        rows=[
            dict(id="toy-unique2",skeleton="((x @0 2) @1 3)",choices=["+","-","*"],status="unique",
                 observations=[dict(x="-2",y="0"),dict(x="0",y="6"),dict(x="3",y="15")],answers=[["+","*"]]),
            smoke_rows()[1],
            dict(id="toy-none2",skeleton="((x @0 2) @1 3)",choices=["+","-","*"],status="none",
                 observations=[dict(x="1",y="99")],answers=[]),
        ]
    train=training_rows(a.seed)
    training_sha=sha256(json.dumps(train,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    prior=Prior(train)
    ranker=None
    if a.phase=="ranked":
        if a.ranker is None or not a.expect_ranker_sha or sha256(a.ranker.read_bytes()).hexdigest()!=a.expect_ranker_sha:
            raise ValueError("masked ranker artifact seal mismatch")
        ranker,meta=load_ranker(a.ranker)
        if meta["seed"]!=a.seed or meta["training_sha256"]!=training_sha:
            raise ValueError("wrong trained ranker provenance")
    elif a.ranker is not None:
        raise ValueError("do not mix oracle timing with a trained model")
    if a.phase=="exact_only":
        methods=("complete_memo","complete_two_pass")
    else:
        methods=("complete_memo","complete_pruned","complete_two_pass","frequency8","lex8","oracle8") if ranker is None else (
                 "complete_memo","complete_pruned","complete_two_pass","frequency8","lex8","shuffled8","ranked8")
    totals={k:{m:Counter() for m in methods} for k in ("has_witness","none")}
    details=[];t=process_time()
    for j,row in enumerate(rows):
        label,allowed=exact_vectors(row)
        true={tuple(x) for x in allowed}
        if label!=row["status"] or true!={tuple(x) for x in row["answers"]}:
            raise ValueError("independent oracle labels disagree")
        space=list(product(row["choices"],repeat=len(context(row["skeleton"]))))
        category="has_witness" if true else "none"
        out={}
        for m in methods[j%len(methods):]+methods[:j%len(methods)]:
            if m=="oracle8" and not true:
                continue
            start=perf_counter()
            if m in ("complete_memo","complete_pruned","complete_two_pass"):
                if m=="complete_memo":
                    r=solve_row(row,backend,routes,method="memo",packed_compare=True,max_masks=cap)
                elif m=="complete_pruned":
                    r=complete_after_pruning(row,backend,routes,space,max_masks=cap)
                else:
                    r=complete_two_pass(row,backend,routes,max_masks=cap)
                if r["status"]!="refused" and {tuple(v) for v in r["answers"]}!=true:
                    raise ValueError("complete proof contradicted independent oracle")
                s,w=witness_status(r,set(space));counts=work(r["proof"]);tiers=None
            else:
                freq=prior.order(row,space)
                if m=="frequency8":
                    prefix=freq[:8]
                elif m=="lex8":
                    prefix=space[:8]
                elif m=="oracle8":
                    # Deliberately labelled capacity control. Never used to
                    # train or run a prediction, nor evaluated for no-solution.
                    prefix=([next(v for v in space if v in true)]+[v for v in freq if tuple(v) not in true])[:8]
                elif m=="shuffled8":
                    z=space.copy()
                    Random(int.from_bytes(sha256((row["id"]+str(a.seed)).encode()).digest()[:8],"little")).shuffle(z)
                    prefix=z[:8]
                else:
                    prefix=rank_candidates(ranker,row["skeleton"],row["choices"],row["observations"],limit=8)
                s,w,counts,tiers=proposals(row,backend,routes,freq,prefix,cap)
            sec=perf_counter()-start
            good=s==("witness" if true else "none")
            if (s=="witness" and w not in true) or (s=="none" and true):
                raise ValueError("unsupported experimental solve claim")
            totals[category][m].update(n=1,exact=good,refused=s=="refused",wall_seconds=sec,**counts)
            if tiers:
                totals[category][m].update(fallback=sum(x["name"]=="fallback" for x in tiers))
            out[m]=dict(status=s,witness=w,exact=good,seconds=sec,work=counts,tiers=tiers)
        details.append(dict(id=row["id"],family=row.get("family"),truth=label,modes=out))
        print(row["id"],label,*(out[m]["status"] for m in out),flush=True)
    result=dict(seed=a.seed,panel=a.panel,phase=a.phase,fixture_sha256=seal,training_sha256=training_sha,
                ranker_sha256=a.expect_ranker_sha,smoke=a.smoke,results=totals,details=details,cpu_seconds=process_time()-t)
    atom(a.out,result)
    if a.smoke and not all(v["exact"]==v["n"] for g in totals.values() for v in g.values()):
        raise ValueError("packed proposal smoke result failed")
    print(json.dumps(dict(results=totals)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("diagnostic","ranked","exact_only"),default="diagnostic")
    p.add_argument("--panel",choices=("held","sparse5"),default="sparse5")
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ranker",type=Path)
    p.add_argument("--expect-ranker-sha")
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())
