"""Sealed radius-three OOD audit, exact version space confined to evaluation."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_hidden_rule_induction_reference import FiniteVersionSpace, evaluate_rule, grammar, lattice
from audit_neural_hidden_rule_atom_projection import WORK_KEYS, integer_counter, projection_values
from audit_neural_hidden_rule_atoms import checked_proposal
from audit_neural_hidden_rule_program import STATUSES, counter_add, report_pairs


def public_radius3(row):
    def point(q):
        if (not isinstance(q,(list,tuple)) or len(q)!=3 or
                any(type(x) is not int or not -3<=x<=3 for x in q)):
            raise ValueError("episode point outside radius-three integer lattice")
        return list(q)
    q=point(row["query"])
    if max(map(abs,q))!=3:
        raise ValueError("query does not leave radius-two training cube")
    ds=row["demos"]
    if not isinstance(ds,(list,tuple)) or not 4<=len(ds)<=7:
        raise ValueError("four to seven bounded demonstrations required")
    demos=[]
    for record in ds:
        if (not isinstance(record,(list,tuple)) or len(record)!=2 or
                type(record[1]) is not int or not -7<=record[1]<=7):
            raise ValueError("invalid bounded demonstration evidence")
        demos.append([point(record[0]),record[1]])
    coords=[tuple(d[0]) for d in demos]
    if tuple(q) in coords or len(set(coords))!=len(coords):
        raise ValueError("duplicate or query-overlapping evidence")
    if sum(max(map(abs,x))==3 for x in coords)<2:
        raise ValueError("insufficient distinct demonstrations outside training cube")
    return dict(demos=demos,query=q)


def assess_radius3(rows,predictor,reference=None):
    ref=reference or FiniteVersionSpace(lattice(-3,3),grammar(),evaluate_rule)
    if not 1<=len(rows)<=512 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("missing/duplicate radius-three episode inventory")
    sealed=[]
    for raw in rows:
        if not isinstance(raw["id"],str) or not isinstance(raw["parent"],str):
            raise ValueError("invalid sealed example identity")
        q=public_radius3(raw)
        z=ref.classification(q["demos"],q["query"])
        state=STATUSES[z.status]
        if state!=raw["status"] or z.answer!=raw["answer"]:
            raise ValueError(f"sealed answer/status disagrees with radius-three version space: {raw['id']}")
        sealed.append((raw,q,z,state))

    counters=defaultdict(Counter)
    parents=defaultdict(list)
    support=Counter()
    work=Counter()
    timing=Counter()
    details=[]
    for raw,q,exact,state in sealed:
        start,wall=process_time(),perf_counter()
        pred=predictor(q)
        cpu_duration,wall_duration=process_time()-start,perf_counter()-wall
        reported,answer,n,ids,d=checked_proposal(pred,32)
        if n or ids or integer_counter(d,"full_program_expansions")!=0:
            raise ValueError("radius-three projected inference may not enumerate full programs")
        w={a:v for a in WORK_KEYS if (v:=integer_counter(d,a)) is not None}
        if w.get("candidate_pair_score_upper_bound",0):
            raise ValueError("unexpected projected program-pair enumeration")
        if ("demo_atom_match_checks" in w and w["demo_atom_match_checks"]!=len(q["demos"])*54*8):
            raise ValueError("radius-three grid work does not replay")
        work.update(w)
        chosen=set(projection_values(d))
        gold=set(exact.possible)
        if answer is not None and chosen!={answer}:
            raise ValueError("projected accepted answer not represented by singleton")
        val=exact.answer
        nc=val is not None and val not in {y for _,y in q["demos"]}
        for group in ("total",state,"family:"+raw.get("family","unclassified")):
            counter_add(counters[group],answer,val,state)
            counters[group]["status_exact"]+=reported==state
        if nc:
            counter_add(counters["no_copy_possible"],answer,val,state)
        parents[raw["parent"]].append((answer==val,val is not None))
        support.update(rows=1,exact_set=chosen==gold,contains_exact_set=gold<=chosen,
                       missing=len(gold-chosen),extra=len(chosen-gold),empty=not chosen,
                       singleton=len(chosen)==1)
        timing.update(episodes=1,predict_cpu_seconds=cpu_duration,predict_wall_seconds=wall_duration)
        for key,bound in (("model_forward_cpu_seconds",cpu_duration),
                          ("model_forward_wall_seconds",wall_duration)):
            if key not in d:continue
            v=d[key]
            if type(v) not in (int,float) or not isfinite(v) or not 0<=v<=bound:
                raise ValueError("invalid measured forward duration")
            timing[key]+=v
        details.append(dict(id=raw["id"],parent=raw["parent"],status=state,target=val,
                            prediction=answer,prediction_status=reported,exact=answer==val,
                            possible=exact.possible,projected=sorted(chosen),no_copy_possible=nc,
                            predict_cpu_seconds=cpu_duration,predict_wall_seconds=wall_duration,
                            model_forward_cpu_seconds=d.get("model_forward_cpu_seconds"),
                            model_forward_wall_seconds=d.get("model_forward_wall_seconds"),
                            work=w))
    pairs=report_pairs(parents)
    return dict(results=counters,parents=pairs,complete_pairs=sum(v["pair"] for v in pairs.values()),
                complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in pairs.values()),
                support_set_diagnostic=support,work=work,prediction_timing=timing,details=details,
                radius=3,domain_points=len(ref.domain),exact_semantic_behaviors=len(ref.behaviors))


def run(a):
    start,wall=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("sealed radius-three panel digest changed")
    z=json.loads(raw)
    rows=z["rows"] if isinstance(z,dict) else z
    if len(rows)!=a.expected_rows:
        raise ValueError("sealed radius-three panel count changed")
    import torch
    if a.decoder=="original":
        from train_neural_hidden_rule_atoms import load_model
    else:
        from train_neural_hidden_rule_ordinal_atoms import load_model
    from neural_hidden_rule_atom_projection import predict
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("weight seed differs from requested evaluation")
    def scored(q):
        receipt=[]
        markers=[]
        def enter(_,args):
            markers.append((perf_counter(),process_time()))
        def exit(_,args,x):
            w,c=markers.pop()
            receipt.append((perf_counter()-w,process_time()-c))
        h1=model.register_forward_pre_hook(enter)
        h2=model.register_forward_hook(exit)
        try: out=predict(model,[q],input_bound=3)
        finally: h1.remove();h2.remove()
        if len(out)!=1 or len(receipt)!=1 or markers:
            raise ValueError("wrong singleton model forward inventory")
        w,c=receipt[0]
        return {**out[0],"diagnostics":{**out[0]["diagnostics"],
                "model_forward_cpu_seconds":c,"model_forward_wall_seconds":w}}
    d=assess_radius3(rows,scored)
    d.update(decoder=a.decoder,seed=a.seed,config=cfg,fixture_sha256=a.fixture_sha,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             cpu_seconds=process_time()-start,wall_seconds=perf_counter()-wall,
             model_input_scope="only visible demonstrations and query; exact evaluator offline")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(d,f,allow_nan=False,indent=2);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps(dict(decoder=a.decoder,seed=a.seed,results=d["results"],complete_pairs=d["complete_pairs"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--decoder",choices=("original","ordinal"),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
