"""Matched-coverage comparison: lexical evidence versus model confidence."""
import argparse
import collections
import hashlib
from pathlib import Path

from experiment_queue import atomic
from research_formal_answer_shape_v651 import load,parse,shape,SOURCES
from research_answer_shape_transfer_v653 import purge,run,ROLES
from research_selective_answer_contract_v654 import choose


def examined(rows):
    hit=set()
    for label in ROLES:
        d=sorted((r for r in rows if r["source"]=="putnam_solving" and shape(r["atype"])==label),
          key=lambda r:hashlib.sha256(("scope-inspect-653:"+r["id"]).encode()).hexdigest())[:3]
        hit.update(r["id"] for r in d)
    return hit


def measures(y,guess,indices):
    return {"right":sum(y[i]==guess[i] for i in indices),"covered":len(indices)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    a=p.parse_args()
    rows,_=parse(load(a.inputs))
    inspected=examined(rows)
    by={}
    for name in SOURCES:
        full_test=[r for r in rows if r["source"]==name]
        fit=purge([r for r in rows if r["source"]!=name and shape(r["atype"]) in ROLES],full_test)
        test=[r for r in full_test if name!="putnam_solving" or r["id"] not in inspected]
        y=[shape(r["atype"]) for r in test]
        picks=[choose(r["problem"])[0] for r in test]
        active=[i for i,e in enumerate(picks) if e is not None]
        result={"evidence":measures(y,picks,active)}
        for seed in (974,1016):
            model,_=run(fit,test,"dual",seed)
            out=[e for e,p in model]
            # Match coverage, never select or rank by test labels.
            rank=sorted(range(len(test)),key=lambda i:(-model[i][1],test[i]["id"]))[:len(active)]
            both=list(i for i in active if out[i]==picks[i])
            result[str(seed)]=dict(model_same_coverage=measures(y,out,rank),
                model_same_items=measures(y,out,active),
                scalar_same_items=measures(y,["scalar"]*len(y),active),
                model_and_evidence_agree=measures(y,out,both))
        by[name]=result
    atomic(a.out,dict(route="matched_coverage_controls_before_routing_promotion",protocol="rule active without labels; model confidence selects same count; same-item and agreement controls; no held tuning",sources=by))
if __name__=="__main__":
    main()
