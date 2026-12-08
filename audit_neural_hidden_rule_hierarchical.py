"""Blind scalar scoring plus separate offline hierarchical-proposal diagnostics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import nsmallest
from itertools import combinations
import json
from math import exp, isclose, log
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_neural_hidden_rule import public, split_fields
from audit_neural_hidden_rule_program import KS, assess, checked_logits, counter_add, report_pairs


G, A = 54, 8
PER_GUARD = A*(A-1)


def logsumexp(xs):
    peak = max(xs)
    return peak + log(sum(exp(x-peak) for x in xs))


def joint_scores(result):
    """Joint log probability over guard and *legal*, unequal arm IDs."""
    guard = checked_logits(result["guard_scores"], G)
    left, right = (result[key] for key in ("left_by_guard","right_by_guard"))
    for heads in (left,right):
        if not isinstance(heads,(list,tuple)) or len(heads)!=G:
            raise ValueError("invalid guard-conditioned head inventory")
        for v in heads:
            checked_logits(v,A)
    reported=result.get("branch_log_normalizers")
    if reported is not None:
        checked_logits(reported,G)
    root = logsumexp(guard)
    for g in range(G):
        # Center each arm's head independently before summation for stability.
        best_l, best_r = max(left[g]), max(right[g])
        a = [v-best_l for v in left[g]]
        b = [v-best_r for v in right[g]]
        legal = [(l,r,a[l]+b[r]) for l in range(A) for r in range(A) if l!=r]
        arm_norm = logsumexp([v for _,_,v in legal])
        if reported is not None and not isclose(reported[g],arm_norm+best_l+best_r,
                                                abs_tol=2e-5,rel_tol=2e-6):
            raise ValueError("model branch normalizer does not match legal-arm joint")
        root_g = guard[g]-root
        for l,r,v in legal:
            yield (g,l,r),root_g+(v-arm_norm)


def rank_programs(result, k=max(KS)):
    if type(k) is not int or not 1<=k<=max(KS):
        raise ValueError("offline top-K exceeds declared cap")
    return [p for p,_ in nsmallest(k,joint_scores(result),key=lambda x:(-x[1],x[0]))]


def inspect_prefixes(row, ranked, execute):
    """Call exact executor at most once per proposed program and point visited."""
    verdicts={}
    checks=queries=0
    supported=[]
    for k,program in enumerate(ranked,1):
        for x,target in row["demos"]:
            checks += 1
            if execute(program,x)!=target:
                break
        else:
            answer=execute(program,row["query"])
            if type(answer) is not int or not -7<=answer<=7:
                raise ValueError("executor emitted an invalid query answer")
            queries += 1
            supported.append(answer)
        if k in KS:
            unique=sorted(set(supported))
            verdicts[k]=dict(checked=k,never_supported=k-len(supported),
                supported=len(supported),demo_evaluations=checks,query_evaluations=queries,
                outputs=unique,first_supported=supported[0] if supported else None,
                consensus=unique[0] if len(unique)==1 else None)
    return verdicts


def compare_orders(st,c,d):
    st["comparisons"] += 1
    for k in KS:
        st[f"top{k}_same_order"] += c[:k]==d[:k]
        st[f"top{k}_overlap"] += len(set(c[:k])&set(d[:k]))
        st[f"top{k}_positions"] += k


def assess_hierarchical(rows, scorer, *, execute=None, permute_demos=False, check_queries=False):
    """Use the established blind scalar scorer unchanged; decorate offline only."""
    if execute is None:
        return assess(rows,scorer,permute_demos=permute_demos)
    received=[]
    def spy(q):
        t=scorer(q)
        received.append((q,t))
        return t
    # No exact program proposals feed into this scalar result.
    p=assess(rows,spy)
    totals={k:{policy:defaultdict(Counter) for policy in ("first_supported","consensus")} for k in KS}
    parents={k:{policy:defaultdict(list) for policy in ("first_supported","consensus")} for k in KS}
    work={k:Counter() for k in KS}
    permutation=Counter()
    query=Counter()
    same_demo=defaultdict(list)
    ranking_calls=0
    extra_model_calls=0
    for (q,t),source,d in zip(received,rows,p["details"],strict=True):
        ranked=rank_programs(t)
        ranking_calls+=1
        stats=inspect_prefixes(q,ranked,execute)
        targets=d["target"]
        state=d["status"]
        if any(v["outputs"] and (state=="contradictory" or
                (state=="unique" and v["outputs"]!=[targets])) for v in stats.values()):
            raise ValueError("ranked legal program contradicts exact independent key")
        for k,z in stats.items():
            work[k].update(rows=1,programs=z["checked"],supported=z["supported"],
                          rejected_demo_mismatch=z["never_supported"],
                          demo_evaluations=z["demo_evaluations"],query_evaluations=z["query_evaluations"],
                          rows_no_support=not z["supported"],rows_disagreement=len(z["outputs"])>1)
            for policy in ("first_supported","consensus"):
                for f in ("total",state):
                    counter_add(totals[k][policy][f],z[policy],targets,state)
                parents[k][policy][source["parent"]].append((z[policy]==targets,targets is not None))
        d["offline_prefixes"]=stats
        if permute_demos:
            re=scorer({"demos":list(reversed(q["demos"])),"query":q["query"]})
            extra_model_calls+=1
            other=rank_programs(re);ranking_calls+=1
            permutation["scalar_same"]+=re["prediction"]==t["prediction"]
            permutation["scalar_permuted_exact"]+=re["prediction"]==targets
            compare_orders(permutation,ranked,other)
        if check_queries:
            # Require the SAME ordered input evidence for this intervention.
            key=(source["parent"],tuple((tuple(point),y) for point,y in q["demos"]))
            same_demo[key].append((tuple(q["query"]),ranked,t["prediction"],targets))
    if check_queries:
        for value in same_demo.values():
            for (qa,ra,pa,ya),(qb,rb,pb,yb) in combinations(value,2):
                if qa==qb:continue
                compare_orders(query,ra,rb)
                query["scalar_changed"]+=pa!=pb
                query["target_changed"]+=ya!=yb
                query["both_scalar_exact"]+=pa==ya and pb==yb
    out={}
    for k in KS:
        sub={}
        for mode in ("first_supported","consensus"):
            groups=report_pairs(parents[k][mode])
            sub[mode]=dict(results=totals[k][mode],parents=groups,
                           complete_pairs=sum(v["pair"] for v in groups.values()),
                           complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in groups.values()))
        out[k]=dict(work=work[k],**sub)
    return {**p,"offline_only":out,"permutation":dict(permutation),"query_invariance":dict(query),
            "ranking_work":dict(rank_calls=ranking_calls,extra_model_calls=extra_model_calls,
                                legal_joint_scores=ranking_calls*G*PER_GUARD,
                                guard_normalizers=ranking_calls,conditional_normalizers=ranking_calls*G)}


def run(a):
    c,w=process_time(),perf_counter()
    rows,digest,retrieval=split_fields(a)
    scorer=execute=cfg=weights=None
    if a.mode=="model":
        import torch
        from train_neural_hidden_rule_hierarchical import load_model,score_row
        from vm_hidden_rule_program_data import execute
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        net,cfg=load_model(a.weights)
        if cfg["seed"]!=a.seed:raise ValueError("weight seed differs from requested evaluation")
        weights=sha256(a.weights.read_bytes()).hexdigest()
        scorer=lambda q:score_row(net,q)
    elif retrieval is not None:
        scorer=lambda q:{"prediction":retrieval.run(q,prior_only=a.mode=="prior")}
    z=assess_hierarchical(rows,scorer,execute=execute,permute_demos=a.permute_demos,
                          check_queries=a.check_queries)
    z.update(seed=a.seed,mode=a.mode,config=cfg,fixture_sha256=digest,weights_sha256=weights,
             offline_policy="ranked-prefix answers are a non-production diagnostic, never scalar inference",
             cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(z,f,allow_nan=False,indent=2);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"results":z["results"],"complete_pairs":z["complete_pairs"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--fit-parents",type=int,default=256)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--mode",required=True,choices=("model","nearest","prior","audit"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--permute-demos",action="store_true")
    p.add_argument("--check-queries",action="store_true")
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model") or (a.fixture is not None and not (a.fixture_sha and a.expected_rows)):
        p.error("weights and seal parameters do not match mode")
    run(a)
