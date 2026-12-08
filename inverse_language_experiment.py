"""Sealed training preparation, candidate oracle and realized neural language audit."""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from inverse_language_oracle_audit import digest, exact_equation, overlaps
from train_value_support_verifier import atom
from vm_inverse_language_candidates import enumerate_candidates, lexical_baseline
from vm_inverse_language_training_data import cases, negatives
from vm_inverse_language_open import candidates as open_candidates


FIXTURE=Path("tests/fixtures/vm_inverse_language_independent.json")
SLOTS={"rate":(2,0),"time":(2,1),"amount":(1,0),"known_time":(2,1),
       "other_time":(3,1),"rate_a":(0,0),"rate_b":(0,1)}
SLOT_ORDER=tuple(SLOTS)


def base_phrase(t):
    return " ".join(t.casefold().split())


def span_text(row,out,ix):
    s=out["spans"][ix]
    return row["text"][s["start"]:s["end"]]


def signature(code):
    """Offline check: exact solution and excluded rational divisor root, if any."""
    sol=exact_equation(code)
    exclusions=[]
    for text in code.split("="):
        node=ast.parse(text.strip(),mode="eval")
        for sub in ast.walk(node):
            if isinstance(sub,ast.BinOp) and isinstance(sub.op,ast.Div) and any(
                    isinstance(x,ast.Name) and x.id=="x" for x in ast.walk(sub.right)):
                state,val=exact_equation(ast.unparse(sub.right)+"=0")
                if state=="unique":exclusions.append(val)
                elif state in ("unsupported","infinite","undefined"):return ("unsupported",None),()
    return sol,tuple(sorted(set(exclusions)))


def candidate_matches(row,out,c,expected):
    if c["family"]!=row["family"]:return False
    spans={k:base_phrase(span_text(row,out,i)) for k,i in c["slots"].items()}
    if "slots" in row:
        known={k:base_phrase(v) for k,v in row["slots"].items()}
        if c["family"]=="parallel_rates":
            if set(known)!=set(spans):return False
            return ({known["rate_a"],known["rate_b"]}=={spans["rate_a"],spans["rate_b"]}
                    and all(known[k]==spans[k] for k in known if k not in ("rate_a","rate_b"))
                    and signature(c["equation"])==expected)
        return spans==known and signature(c["equation"])==expected
    return sorted(spans.values())==sorted(map(base_phrase,row["roles"])) and signature(c["equation"])==expected


def candidates(row, open_mode=False):
    # No gold, answer, domain calculation, or hidden outcome enters enumeration.
    d=(open_candidates if open_mode else enumerate_candidates)(row["text"])
    if d["status"]=="ok" and len(d["candidates"])>(23 if open_mode else 24):
        # Same computational bound in both trainable arms and lexical control.
        d.update(status="refused",reason="experimental_candidate_bound",candidates=[])
    return d


def pack(row,out,abstain=False):
    text=row["text"]; q=text.index("?")+1
    q0=max(text.rfind(".",0,q),text.rfind("!",0,q))+1
    d=dict(text=text,target_span=[q0,q],candidates=[
        dict(spans=[[out["spans"][c["slots"][k]][v] for v in ("start","end")]
                    for k in SLOT_ORDER if k in c["slots"]],
             edges=[list(SLOTS[k]) for k in SLOT_ORDER if k in c["slots"]])
        for c in out["candidates"]])
    if abstain:d["candidates"].append({"kind":"abstain"})
    return d


def analyze(rows,open_mode=False):
    counts=Counter();details=[];training=[]
    for d in rows:
        expected=signature(d["equation"]) if d["status"]=="unique" else None
        if expected is not None and expected[0]!=("unique",Q(d["answer"])):
            raise ValueError("bad exact key: "+d["id"])
        out=candidates(d,open_mode)
        gold=[i for i,c in enumerate(out["candidates"]) if expected is not None and candidate_matches(d,out,c,expected)]
        top=lexical_baseline(d["text"],out) if out["status"]=="ok" else None
        counts.update(n=1,positives=int(expected is not None),controls=int(expected is None),
                      covered=int(bool(gold)),multiple=int(bool(gold) and len(out["candidates"])>1),
                      lexical_gold=int(top in gold),guarded=int(expected is None and top is None),
                      guard_accepts=int(expected is None and top is not None))
        if len(gold)==1 and (open_mode or len(out["candidates"])>1):
            a=pack(d,out,abstain=open_mode);a["gold"]=gold[0];training.append(a)
        if open_mode and expected is None and d.get("id","").startswith("inv-lang-unavailable-") and len(out["candidates"]):
            a=pack(d,out,abstain=True);a["gold"]=len(out["candidates"]);training.append(a)
        details.append(dict(id=d["id"],parent=d["parent"],family=d["family"],candidate_count=len(out["candidates"]),
                            expected_status=d["status"],contains_gold=bool(gold),gold_indices=gold,
                            lexical_top=top,reason=out["reason"]))
    return counts,details,training


def prepare(a):
    start=process_time(); held=json.loads(a.fixture.read_bytes());tr=cases("train");de=cases("dev")
    if a.open_mode:
        tr+=negatives("train");de+=negatives("dev")
    dup=overlaps([(s,x["id"],x["text"]) for s,bb in (("train",tr),("dev",de),("held",held)) for x in bb])
    groups={}
    for s, raw in (("train",tr),("dev",de),("held",held)):
        m,d,w=analyze(raw,a.open_mode); groups[s]=dict(counts=m,details=d)
        if s=="train":atom(a.fit_data,{"rows":w})
    o=dict(fixture_sha=sha256(a.fixture.read_bytes()).hexdigest(),train_digest=digest(tr),dev_digest=digest(de),
           fit_data_sha=sha256(a.fit_data.read_bytes()).hexdigest(),groups=groups,overlap=dup,cpu_seconds=process_time()-start)
    atom(a.out,o);print(json.dumps({k:v["counts"] for k,v in groups.items()}))
    # Only near matches to independently authored held would contaminate the test.
    if ((a.open_mode and groups["train"]["counts"]["guard_accepts"]<30) or groups["train"]["counts"]["multiple"]<60 or groups["held"]["counts"]["covered"]<20
            or any(sum(s=="held" for s,_ in grp) for grp in dup["exact"]["examples"]+dup["number_mask"]["examples"])
            or any("held" in k and v for k,v in dup["near_mask_fourgram"]["counts"].items())):
        raise ValueError("predeclared data/candidate gate did not pass; evidence retained")


def evaluate(a):
    import torch
    from audit_adaptive_rational_input import load_stack
    from experimental_neural_inverse import format_value, solve
    from vm_inverse_language_ranker import load_ranker, rank_row
    from vm_inverse_policy import load_policy
    from vm_math_affine_neural_expression import parser_for
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    dataset=json.loads(a.fixture.read_bytes())
    _, b, ar,*_=load_stack(a.stack,a.seed)
    p,pmeta=load_policy(a.inverse)
    if pmeta["seed"]!=a.seed or pmeta["arm"]!="local":raise ValueError("wrong frozen inverse")
    syntax=parser_for(7 if a.seed==37 else 23)
    models={}; weights={}
    for arm, path in zip(a.arm_names,(a.aligned,a.shuffled),strict=True):
        m,v,cfg=load_ranker(path)
        if (cfg["seed"],cfg["arm"])!=(a.seed,arm):raise ValueError("wrong ranker checkpoint")
        models[arm]=(m,v);weights[arm]=sha256(path.read_bytes()).hexdigest()
    totals=defaultdict(Counter); by_family=defaultdict(lambda:defaultdict(Counter)); pairs=defaultdict(lambda:defaultdict(list))
    details=[];contrasts=defaultdict(lambda:defaultdict(list));start=process_time()
    for j,row in enumerate(dataset):
        s=row["status"]=="unique";gold=signature(row["equation"]) if s else None;out=candidates(row,a.open_mode)
        choices={};timings={}
        for label in ("lexical",*a.arm_names):
            t=perf_counter()
            if out["status"]!="ok":
                idx=None
            elif label=="lexical":
                idx=lexical_baseline(row["text"],out)
            elif len(out["candidates"])==1 and not a.open_mode:
                idx=0
            else:
                scores=rank_row(*models[label],pack(row,out,abstain=a.open_mode))
                idx=max(range(len(scores)),key=scores.__getitem__)
                if idx>=len(out["candidates"]):idx=None
            timings[label]=perf_counter()-t;choices[label]=idx
        x0={}
        modes=list(choices);modes=modes[j%3:]+modes[:j%3]
        for label in modes:
            idx=choices[label]; c=None if idx is None else out["candidates"][idx]
            sources=(s and c is not None and sorted(map(base_phrase,row["roles"]))==
                     sorted(base_phrase(span_text(row,out,i)) for i in c["slots"].values()))
            equiv=s and c is not None and signature(c["equation"])==gold
            t=perf_counter()
            if c is not None:
                st=solve(c["equation"],syntax,p,b,ar,width=24)
                value=format_value(st["value"]);accepted=st["status"]=="unique" and st["forward_verified"]
            else:
                value=None;accepted=False
            seconds=perf_counter()-t+timings[label]
            ans=bool(s and accepted and Q(value)==Q(row["answer"]))
            full=bool(ans and c is not None and c["family"]==row["family"] and sources and equiv)
            q=dict(n=1,expected_positive=int(s),sources=int(sources),equation=int(equiv),answer=int(ans),full=int(full),
                 wrong_positive=int(s and accepted and not full),bad_control=int(not s and accepted),
                 refused_positive=int(s and not accepted),seconds=seconds)
            for m in (totals[label],by_family[row["family"]][label]):m.update(q)
            if s:pairs[label][row["parent"]].append(full)
            contrasts[label][row["parent"]].append((s,full if s else not accepted))
            x0[label]=dict(**q,candidate=idx,chosen_equation=None if c is None else c["equation"],value=value)
        details.append(dict(id=row["id"],parent=row["parent"],family=row["family"],policies=x0))
    grouped={arm:dict(both=sum(len(xs)==2 and all(xs) for xs in g.values()),parents=len(g)) for arm,g in pairs.items()}
    counter={}
    for arm, dd in contrasts.items():
        both=[xs for xs in dd.values() if len(xs)==2 and sum(p for p,_ in xs)==1]
        counter[arm]=dict(both=sum(all(ok for _,ok in xs) for xs in both),parents=len(both))
    d=dict(seed=a.seed,fixture_sha=sha256(a.fixture.read_bytes()).hexdigest(),weights=weights,contrast_pairs=counter,
           results=totals,by_family=by_family,pairs=grouped,details=details,cpu_seconds=process_time()-start)
    atom(a.out,d);print(json.dumps({"counts":totals,"pairs":grouped}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","evaluate"))
    p.add_argument("--fixture",type=Path,default=FIXTURE)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--open-mode",action="store_true")
    p.add_argument("--arm-names",nargs=2,default=("aligned","shuffled"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--out",type=Path,required=True)
    for k in ("fit-data","aligned","shuffled","inverse"):p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.mode=="prepare" and a.fit_data:prepare(a)
    elif a.mode=="evaluate" and a.aligned and a.shuffled and a.inverse:evaluate(a)
    else:p.error("missing data/checkpoint paths")
