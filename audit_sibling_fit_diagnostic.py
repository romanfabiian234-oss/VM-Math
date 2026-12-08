"""Distinguish acquisition on the fit variants from generalization to sealed panels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import evaluate,load_checkpoint
from audit_cross_op_pilot import changes,predict
from audit_neural_plan_execution import arithmetic
from audit_relation_pairs import both
from learned_division_selector import Ranker


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    raw=a.panel.read_bytes()
    e=json.loads(a.evidence.read_text())
    if not e["fit_ready"] or sha256(raw).hexdigest()!=e["compiled_sha256"]:
        raise ValueError("unknown fitted corpus")
    sheet=json.loads(raw)
    accepted={r["source_id"]:r for r in json.loads(a.accepted.read_text())}
    if not set(r["source_id"] for r in sheet)<=set(accepted):
        raise ValueError("unreviewed training targets")
    proofs=[];questions=[]
    for row in sheet:
        j=accepted[row["source_id"]]
        proofs.extend(row["forms"])
        questions.extend(dict(question=j["body"]+" "+q,answer=f"#### {v}") for q,v in zip(j["queries"],j["answers"],strict=True))
    core=arithmetic(a.arithmetic);division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic checkpoint")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    output={};pieces={}
    cache={}
    for arm,path in zip(("ordinary","contrast"),a.weights,strict=True):
        net,v,c=load_checkpoint(path)
        if c["seed"]!=a.seed or c["sibling_goal_training"]!=arm or c["sibling_goal_corpus_sha256"]!=e["compiled_sha256"]:
            raise ValueError("branch mismatch")
        p,q,s=predict(net,proofs)
        a1=evaluate(path,questions,core,division,offline=False,with_indices=True,loaded=(net,v,c),arith_cache=cache)
        y=set(a1["verified_indices"]["neural"])
        output[arm]=dict(first=len(p),whole=len(q),answer=len(y),first_pairs=both(p,len(proofs)),
                         whole_pairs=both(q,len(proofs)),answer_pairs=both(y,len(proofs)),departures=s)
        pieces[arm]=(p,q,y)
    return dict(seed=a.seed,rows=len(proofs),results=output,paired_changes={
        k:changes(pieces["ordinary"][i],pieces["contrast"][i]) for i,k in enumerate(("first","whole","answer"))},
        scope="in-training paired questions only; no independence or generalization claim")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","evidence","accepted"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
