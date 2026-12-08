"""Blind learned conditional-chain audit; all reference arithmetic is offline."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

from audit_hidden_rule_induction_reference import evaluate_rule, grammar

GUARDS=tuple(dict.fromkeys(rule[:6] for _,rule in grammar()))
assert len(GUARDS)==54
BOUNDS={"fixed":7,"wide":31,"continuous":31}


def canonical_public(row):
    initial,steps=row["initial"],row["steps"]
    intbound=lambda x,lo,hi:type(x) is int and lo<=x<=hi
    if not intbound(initial,-7,7) or not isinstance(steps,(tuple,list)) or not 1<=len(steps)<=128:
        raise ValueError("invalid bounded chain inventory")
    out=[]
    for s in steps:
        if isinstance(s,dict):
            g,t,f,xy=(s[key] for key in ("guard","true_arm","false_arm","operands"))
        elif isinstance(s,(list,tuple)) and len(s)==5:
            g,t,f,*xy=s
        else:
            raise ValueError("invalid chain instruction")
        if (not intbound(g,0,53) or not intbound(t,0,7) or not intbound(f,0,7) or t==f or
                not isinstance(xy,(list,tuple)) or len(xy)!=2 or any(not intbound(v,-2,2) for v in xy)):
            raise ValueError("invalid guard, factor ID, or explicit operand")
        out.append(dict(guard=g,true_arm=t,false_arm=f,operands=list(xy)))
    return initial,out


def reference_trace(initial,steps):
    """Independent exact integer trajectories, without decoder caps or rounding."""
    trace=[]
    state=initial
    for s in steps:
        g,i,j=(s[x] for x in ("guard","true_arm","false_arm"))
        coords=(state,*s["operands"])
        a,b,c,op,rhs,rel=GUARDS[g]
        lhs=coords[a]+coords[b] if op=="+" else coords[a]-coords[b]
        rval=coords[c] if rhs=="third" else 0
        branch=(lhs<rval if rel=="lt" else lhs<=rval if rel=="le" else lhs==rval)
        out=evaluate_rule((*GUARDS[g],i,j),coords)
        trace.append(dict(before=state,branch=branch,arm=i if branch else j,after=out))
        state=out
    return trace


def agree_prefix(observed,wanted,project):
    count=0
    for x,y in zip(observed,wanted):
        if project(x)!=y:break
        count+=1
    return count


def runtime_transition(event):
    return dict(before=event["state_before"],branch=event.get("branch"),after=event.get("state_after"))


def assess_chain(rows,executor,*,mode):
    if mode not in BOUNDS or not 1<=len(rows)<=512:
        raise ValueError("unrecognized mode or held inventory")
    vetted=[]
    ids=set()
    for row in rows:
        uid,pid=row.get("id"),row.get("parent")
        if not isinstance(uid,str) or uid in ids or not isinstance(pid,str):
            raise ValueError("invalid or duplicate chain ID")
        ids.add(uid)
        initial,steps=canonical_public(row)
        tr=reference_trace(initial,steps)
        plain=[{k:t[k] for k in ("before","branch","after")} for t in tr]
        if (plain!=row["trace"] or tr[-1]["after"]!=row["final"] or row["depth"]!=len(steps)):
            raise ValueError(f"sealed expected trajectory disagrees with independent replay: {uid}")
        peak=max([abs(initial),*(abs(t["after"]) for t in tr)])
        if peak>31 or row["state_class"]!=("bounded" if peak<=7 else "wide"):
            raise ValueError("inconsistent frozen state-width classification")
        vetted.append((row,initial,steps,plain,peak))

    counts=defaultdict(Counter)
    failures=Counter()
    causes=Counter()
    parents=defaultdict(list)
    details=[]
    for row,initial,steps,wanted,peak in vetted:
        c,w=process_time(),perf_counter()
        got=executor(initial,steps,mode=mode)
        cpu,wall=process_time()-c,perf_counter()-w
        state=got["status"]
        out=got["answer"]
        if state=="ok":
            if type(out) is not int or abs(out)>BOUNDS[mode]:
                raise ValueError("success emitted unbounded runtime answer")
        elif state not in ("overflow","uncertain","invalid","refused") or out is not None:
            raise ValueError("atomic failure emitted partial answer or unknown status")
        trace=got["trace"]
        if (not isinstance(trace,(tuple,list)) or len(trace)>len(steps) or
                (state=="ok" and len(trace)!=len(steps))):
            raise ValueError("malformed admitted runtime trace")
        if got.get("certificate",False) is not False:
            raise ValueError("uncertified chain cannot claim proof")
        for j,event in enumerate(trace):
            s=steps[j]
            if ("index" in event and event["index"]!=j or any(
                    key in event and event[key]!=s[key]
                    for key in ("guard","true_arm","false_arm","operands"))):
                raise ValueError("observed transition is from a different typed instruction")
        n=got["model_calls"]
        if type(n) is not int or not 0<=n<=len(steps):
            raise ValueError("neural-step count outside bounded chain")
        prefix=agree_prefix(trace,wanted,runtime_transition)
        # Continuous mode may preserve the rounded ordinal sequence while its
        # latent registers differ. Report that separately, never claim exact.
        decoded=[]
        prior=initial
        for event in trace:
            after=event.get("predicted_value") if "state_after" in event else None
            decoded.append(dict(before=prior,branch=event.get("branch"),after=after))
            prior=after
        decoded_prefix=agree_prefix(decoded,wanted,lambda x:x)
        terminal=state=="ok" and out==row["final"]
        exact=terminal and prefix==len(steps)
        first_failure=None if exact else min(prefix+1,len(steps))
        cause=(None if exact else
               "wrong_confident_transition" if prefix<len(trace) and
               runtime_transition(trace[prefix])["after"] is not None else
               "explicit_range_rejection" if state=="overflow" else
               "explicit_low_confidence" if state=="uncertain" else
               "invalid_or_other_rejection" if state!="ok" else "wrong_terminal_receipt")
        expected_cross=next((i for i,t in enumerate(wanted,1)
                             if max(abs(t["before"]),abs(t["after"]))>BOUNDS[mode]),None)
        work={}
        for key in ("learned_step_dispatches","learned_guard_evaluations",
                    "learned_arm_evaluations","ordinal_candidate_scores","public_full_forward_calls"):
            v=got.get(key)
            if v is not None:
                if type(v) is not int or v<0:raise ValueError("invalid runtime work counter")
                work[key]=v
        groups=("total",f"depth:{len(steps)}",
                f"width:{row['state_class']}",f"family:{row.get('family','unclassified')}")
        for group in groups:
            counts[group].update(work)
            counts[group].update(rows=1,trace_exact=exact,terminal_exact=terminal,
                                 decoded_trace_exact=terminal and decoded_prefix==len(steps),
                                 accepted=state=="ok",wrong_confident_return=state=="ok" and not exact,
                                 wrong_terminal_answer=state=="ok" and not terminal,
                                 false_refusal=state!="ok" and expected_cross is None,
                                 overflow_rejected=state=="overflow",uncertain_rejected=state=="uncertain",
                                 expected_range_violation=expected_cross is not None,
                                 accepted_past_declared_range=state=="ok" and expected_cross is not None,
                                 first_reject_matches_range=(state=="overflow" and first_failure==expected_cross),
                                 neural_steps=n,wall_seconds=wall,cpu_seconds=cpu)
        if first_failure is not None:
            failures[str(first_failure)]+=1
            causes[cause]+=1
        parents[row["parent"]].append(exact)
        details.append(dict(id=row["id"],parent=row["parent"],depth=len(steps),width_class=row["state_class"],
                status=state,expected_final=row["final"],answer=out,terminal_exact=terminal,
                trace_exact=exact,matching_prefix=prefix,decoded_matching_prefix=decoded_prefix,
                first_failure_step=first_failure,work=work,
                first_failure_type=cause,expected_range_crossing_step=expected_cross,
                expected_peak_abs=peak,stop_reason=got.get("stop_reason"),
                neural_steps=n,wall_seconds=wall,cpu_seconds=cpu,
                runtime_wall_seconds=got.get("wall_seconds"),runtime_cpu_seconds=got.get("cpu_seconds")))
    pp={p:dict(rows=len(rows),complete=all(rows)) for p,rows in parents.items()}
    return dict(results=counts,parents=pp,full_parents=sum(z["complete"] for z in pp.values()),
                first_failure_steps=failures,first_failure_causes=causes,details=details)


def run(a):
    w,c=perf_counter(),process_time()
    raw=a.fixture.read_bytes()
    if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("sealed chain panel digest changed")
    z=json.loads(raw)
    rows=z["rows"] if isinstance(z,dict) else z
    if len(rows)!=a.expected_rows:
        raise ValueError("sealed chain panel size differs")
    import torch
    from train_neural_hidden_rule_ordinal_atoms import load_model
    from neural_hidden_rule_ordinal_chain import execute
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("weight seed disagrees with evaluation arm")
    def predict(initial,steps,*,mode):
        return execute(model,initial,steps,decoder=mode)
    result=assess_chain(rows,predict,mode=a.mode)
    result.update(seed=a.seed,mode=a.mode,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                  fixture_sha256=a.fixture_sha,config=cfg,cpu_seconds=process_time()-c,
                  wall_seconds=perf_counter()-w,
                  methodology="independent exact reference checks only; runtime receives initial and typed steps")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(result,f,allow_nan=False,indent=2);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps(dict(mode=a.mode,seed=a.seed,results=result["results"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--mode",choices=tuple(BOUNDS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
