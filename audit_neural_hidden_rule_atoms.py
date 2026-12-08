"""Compare neural-only atom evidence answers against offline independent truth."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_hidden_rule_induction_reference import v1_reference
from audit_neural_hidden_rule import public, split_fields
from audit_neural_hidden_rule_program import STATUSES, counter_add, report_pairs


ABSTAIN = {"ambiguous", "contradictory", "refused", "abstain"}


def checked_proposal(raw, k):
    if not isinstance(raw,dict) or not {"status","answer","candidates"} <= raw.keys():
        raise ValueError("missing neural atom prediction")
    status,answer,candidates=raw["status"],raw["answer"],raw["candidates"]
    if status=="unique":
        if type(answer) is not int or not -7<=answer<=7:
            raise ValueError("invalid neural atom answer")
    elif status not in ABSTAIN or answer is not None:
        raise ValueError("refusal emitted an answer or unknown status")
    if not isinstance(candidates,(tuple,list)) or len(candidates)>k:
        raise ValueError("invalid or over-budget neural proposals")
    d=raw.get("diagnostics",{})
    if not isinstance(d,dict):
        raise ValueError("invalid neural diagnostics")
    proposed=d.get("full_program_expansions",len(candidates))
    if type(proposed) is not int or not len(candidates)<=proposed<=k:
        raise ValueError("inconsistent actual proposal count")
    if d.get("certificate",False) is not False:
        raise ValueError("heuristic atom prediction cannot claim a certificate")
    ids=[]
    for candidate in candidates:
        if not isinstance(candidate,dict):
            raise ValueError("candidate is not a factor record")
        triple=tuple(candidate.get(k) for k in ("guard","true_arm","false_arm"))
        g,l,r=triple
        if (any(type(v) is not int for v in triple) or not 0<=g<54 or
            not 0<=l<8 or not 0<=r<8 or l==r or triple in ids):
            raise ValueError("invalid or duplicate physical factor IDs")
        ids.append(triple)
    return status,answer,proposed,ids,d


def rotation(demos):
    """Fixed one-position output shift; preserve input order and value histogram."""
    y=[v for _,v in demos]
    return [[x,v] for (x,_),v in zip(demos,y[1:]+y[:1],strict=True)]


def assess_atoms(rows,predictor,*,k=32,mode="model",reference=None):
    if type(k) is not int or not 1<=k<=32 or mode not in ("model","permuted"):
        raise ValueError("out-of-scope atom run")
    ref=reference or v1_reference()
    totals=defaultdict(Counter)
    parents=defaultdict(list)
    nc_parents=defaultdict(list)
    counters=Counter()
    timing=Counter()
    details=[]
    ids=set()
    for row in rows:
        uid,pid=row.get("id"),row.get("parent")
        if not isinstance(uid,str) or uid in ids or not isinstance(pid,str):
            raise ValueError("invalid or duplicate episode identity")
        ids.add(uid)
        src=public(row)
        if any(x==src["query"] for x,_ in src["demos"]):
            raise ValueError("answer spoiled by overlapping query point")
        shifted=rotation(src["demos"]) if mode=="permuted" else src["demos"]
        q={"demos":shifted,"query":src["query"]}
        # Original labels/answers, identifiers, family and exact interpreter
        # are absent from predictor inputs. Time singleton latency as called.
        t,c=perf_counter(),process_time()
        output=predictor(q,k=k)
        wall,cpu=perf_counter()-t,process_time()-c
        status,answer,n_prop,factor_ids,d=checked_proposal(output,k)
        n_return=len(factor_ids)
        forward=d.get("model_forward_wall_seconds")
        if forward is not None and (type(forward) not in (int,float) or
                                    not isfinite(forward) or not 0<=forward<=wall):
            raise ValueError("invalid forward-timing receipt")
        if forward is not None:
            timing.update(forward_measured_episodes=1,model_forward_wall_seconds=forward)
        # Validate both original frozen labels and, report only, new
        # counterfactual evidence labels. Primary always targets original.
        exact=ref.classification(src["demos"],src["query"])
        intended=STATUSES[exact.status]
        if (intended,exact.answer)!=(row["status"],row["answer"]):
            raise ValueError(f"sealed atom label differs from independent oracle: {uid}")
        proposal_status=isinstance(status,str) and status==intended
        val=exact.answer
        copied=answer is not None and answer in {y for _,y in q["demos"]}
        no_copy_eligible=val is not None and val not in {y for _,y in src["demos"]}
        family=row.get("family","unclassified")
        for group in set(("total",intended,f"family:{family}")):
            counter_add(totals[group],answer,val,intended)
            totals[group].update(status_exact=int(proposal_status),actual_proposals=n_prop,
                                 returned_candidates=n_return,copied_answer=int(copied))
        if no_copy_eligible:
            counter_add(totals["no_copy_possible"],answer,val,intended)
            nc_parents[pid].append((answer==val,True))
        parents[pid].append((answer==val,val is not None))

        changed=shifted!=src["demos"]
        counterfactual=None
        if mode=="permuted":
            a=ref.classification(q["demos"],q["query"])
            altered=STATUSES[a.status]
            counterfactual=dict(status=altered,answer=a.answer,exact=answer==a.answer)
            counters.update(episodes=1,permutation_changed=int(changed),
                            original_answer_or_status_changed=int((altered,a.answer)!=(intended,val)),
                            diagnostic_shifted_exact=int(answer==a.answer),
                            diagnostic_shifted_status_exact=int(status==altered),
                            diagnostic_false_accept=int(a.answer is None and answer is not None))
        timing.update(episodes=1,wall_seconds=wall,cpu_seconds=cpu)
        details.append(dict(id=uid,parent=pid,family=family,status=intended,target=val,
                            prediction=answer,prediction_status=status,exact=answer==val,
                            status_exact=proposal_status,actual_proposals=n_prop,
                            returned_candidates=n_return,factor_ids=factor_ids,
                            model_points=d.get("model_points_this_episode"),
                            candidate_pair_score_upper_bound=d.get("candidate_pair_score_upper_bound"),
                            model_forward_wall_seconds=forward,predict_wall_seconds=wall,
                            predict_cpu_seconds=cpu,no_copy_possible=no_copy_eligible,
                            copied_from_seen_outputs=copied,diagnostic_permuted=counterfactual))
    pp=report_pairs(parents)
    np=report_pairs(nc_parents)
    ordered=sorted(r["predict_wall_seconds"] for r in details)
    if ordered:
        timing["p50_wall_seconds"]=ordered[(len(ordered)-1)//2]
        timing["p95_wall_seconds"]=ordered[(95*len(ordered)+99)//100-1]
    return dict(results=totals,parents=pp,complete_pairs=sum(v["pair"] for v in pp.values()),
                complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in pp.values()),
                no_copy_pairs=dict(eligible=sum(v["rows"]==2 for v in np.values()),
                                   exact=sum(v["pair"] for v in np.values())),
                no_copy_scope="Original uniquely determined target is absent from all shown outputs; scoring only, no gold-aware masking.",
                prediction_timing=timing,permutation=dict(counters),details=details)


def run(a):
    c,w=process_time(),perf_counter()
    rows,digest,_=split_fields(a)
    import torch
    from train_neural_hidden_rule_atoms import load_model
    from neural_hidden_rule_atom_inference import predict
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("wrong checkpoint seed")
    def fn(q,k):
        times=[]
        last=[]
        def enter(_model,_args):
            last.append(perf_counter())
        def exit(_model,_args,_value):
            times.append(perf_counter()-last.pop())
        h0=model.register_forward_pre_hook(enter)
        h1=model.register_forward_hook(exit)
        try: z=predict(model,[q],k=k)
        finally:
            h0.remove();h1.remove()
        if not isinstance(z,(list,tuple)) or len(z)!=1 or len(times)!=1 or last:
            raise ValueError("predictor did not preserve singleton and one-forward inventory")
        return {**z[0],"diagnostics":{**z[0]["diagnostics"],"model_forward_wall_seconds":times[0]}}
    r=assess_atoms(rows,fn,k=a.k,mode=a.mode)
    r.update(mode=a.mode,seed=a.seed,fixture_sha256=digest,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             config=cfg,k=a.k,model_runtime="neural-only; complete exact interpretation confined to audit",
             wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",delete=False,dir=a.out.parent) as f:
            tmp=Path(f.name);json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,a.out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"complete_pairs":r["complete_pairs"],"results":r["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--fit-parents",type=int,default=256)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--mode",required=True,choices=("model","permuted"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--k",type=int,choices=(1,4,16,32),default=32)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.fixture is not None and not (a.fixture_sha and a.expected_rows):
        p.error("sealed panel requires SHA and expected row count")
    run(a)
