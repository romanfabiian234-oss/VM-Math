"""Blind typed-program scoring; keep answers out of all candidate scorers."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_neural_unit_program_preflight import dimension_scoped_targets
from neural_unit_program_contract import candidate_programs,evaluate,identity,public_candidates
from vm_unit_program_training_data import training_rows


SURFACE=re.compile(r"(?<![\w,./+-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:/\d+|\.\d+)?")
CAND_FIELDS=("id","start","end","value","unit")


def seal_row(row):
    """Return only raw text and checked physical candidate metadata."""
    query=row["query"]
    if not isinstance(query,str) or not 1<=len(query)<=480:
        raise ValueError("bounded query required")
    out={"story":row["story"],"query":query,
         "candidates":[{k:x[k] for k in CAND_FIELDS} for x in row["candidates"]]}
    cs=public_candidates(out)
    spans=sorted(c["span"] for c in cs.values())
    if any(end>start for (_,end),(start,_) in zip(spans,spans[1:])):
        raise ValueError("overlapping physical candidate mentions")
    for c in out["candidates"]:
        m=SURFACE.match(out["story"],c["start"])
        if (m is None or m.end()>c["end"] or
                Fraction(m[0].replace(",",""))!=Fraction(c["value"])):
            raise ValueError("candidate numeral is not grounded in its physical span")
    return out


def compare_prediction(public,gold,prediction):
    public=seal_row(public)
    row={**public,"program":gold["program"],"answer":gold["answer"]}
    result=evaluate(row,prediction)
    p,y=identity(prediction),identity(gold["program"])
    intended_unit=None if y is None else y[3]
    value_only=result["exact_answer"]
    result["value_only"]=value_only
    result["exact_answer"]=bool(value_only and p is not None and p[3]==intended_unit)
    if p is None or y is None:
        result["changed_source"]=False
    elif y[0] in ("+","*"):
        result["changed_source"]=set(p[1:3])!=set(y[1:3])
    else:
        result["changed_source"]=p[1:3]!=y[1:3]
    result["full"]=p is None if y is None else bool(result["typed_plan"] and result["exact_answer"])
    return result


def frozen_inventory(row):
    quantities=public_candidates(row)
    return {identity(p) for p in candidate_programs(row,dimension_scoped_targets(row,quantities))}


def evaluate_panel(rows,gold,scorer,*,inventory_fn=frozen_inventory):
    """Scorer receives only the same frozen public schema for every policy."""
    if len(rows)!=len(gold) or not 1<=len(rows)<=512:
        raise ValueError("separate public and key inventories differ")
    key={r["id"]:r for r in gold}
    if len(key)!=len(gold) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("duplicate row identity")
    totals=defaultdict(Counter); group=defaultdict(list); details=[]
    c_start=perf_counter()
    for public in rows:
        ref=key[public["id"]]
        if ref["parent"]!=public["parent"]:
            raise ValueError("parent identity differs between inputs and key")
        case=seal_row(public)
        family=ref["family"]
        want=identity(ref["program"])
        available=inventory_fn(case)
        res=scorer(case) if scorer is not None else {"prediction":None}
        if not isinstance(res,dict) or "prediction" not in res:
            raise ValueError("no bounded plan from scorer")
        sent=identity(res["prediction"])
        if sent is not None and sent not in available:
            raise ValueError("scorer emitted plan outside common frozen inventory")
        z=compare_prediction(case,ref,res["prediction"])
        if want is not None and not compare_prediction(case,ref,ref["program"])["full"]:
            raise ValueError("independent expected result does not replay exactly")
        if want is None and ref["answer"] is not None:
            raise ValueError("unsupported key has an asserted result")
        covered=bool(want is not None and want in available)
        rankings=res.get("scores")
        forced_rank=None; margin=None; ranked_count=0; ineligible_count=0
        if rankings:
            seen=set(); ordinals=[]
            for record in rankings:
                i=identity(record["program"]);s=record["score"]
                if i not in available or i in seen:
                    raise ValueError("scorer ranks malformed or duplicate candidate")
                seen.add(i)
                if s is None and record.get("eligible") is False:
                    ineligible_count+=1
                    continue
                if type(s) not in (int,float) or not math.isfinite(s):
                    raise ValueError("scorer yielded invalid score")
                ordinals.append((i,s))
            if seen!=available:
                raise ValueError("scorer did not account for exact common inventory")
            ranked_count=len(ordinals)
            ordinals.sort(key=lambda w:-w[1])
            if want is not None:
                forced_rank=next((n for n,(i,_) in enumerate(ordinals,1) if i==want),None)
            if len(ordinals)>0 and math.isfinite(res.get("none_score",float("nan"))):
                margin=ordinals[0][1]-res["none_score"]
        values=dict(rows=1,positive=int(want is not None),coverage=int(covered),
          full=int(z["full"]),full_supported=int(z["full"] and want is not None),
          full_unsupported=int(z["full"] and want is None),false_accept=int(z["false_accept"]),
          unsafe_attempt=int(z["unsafe_attempt"]),source_errors=int(z["changed_source"]),
          answer_only_wrong_plan=int(z["exact_answer"] and not z["typed_plan"]),
          negative_rows=int(want is None),ranked_plans=ranked_count,explicitly_filtered_plans=ineligible_count,
          top1_supported=int(forced_rank==1),
          top3_supported=int(forced_rank is not None and forced_rank<=3),
          correct_target_unit=int(want is not None and sent is not None and want[3]==sent[3]))
        totals["total"].update(values);totals[family].update(values)
        group[ref["parent"]].append((z["full"],want is not None,family))
        details.append(dict(id=public["id"],parent=ref["parent"],family=family,
                            expected_program=ref["program"],prediction=res["prediction"],metrics=z,
                            expected_answer=ref["answer"],candidate_count=len(available),
                            covered=covered,gold_rank=forced_rank,top_margin=margin,
                            ranked_count=ranked_count,explicitly_filtered_count=ineligible_count))
    by_parent={}
    for p,items in group.items():
        status=len(items)==2 and all(x[0] for x in items)
        supported=len(items)==2 and all(x[1] for x in items)
        by_parent[p]=dict(pair=status,supported_pair=supported,family=items[0][2],rows=len(items))
        if len(items)==2:
            for d in (totals[items[0][2]],totals["total"]):
                d["pairs"]+=1;d["full_pairs"]+=status
                d["supported_pairs"]+=supported;d["full_supported_pairs"]+=supported and status
    return dict(results=totals,details=details,parents=by_parent,wall_seconds=perf_counter()-c_start)



def panel_overlap(rows,seed):
    # Coarse checks catch exact or trivial numeric/name changes. They cannot
    # certify that no shared rationale or topic exists.
    lookup={}
    for n in (37,83):
        for split in ("train","dev"):
            for r in training_rows(n,count=96 if split=="train" else 24,split=split):
                lookup[r["id"]]=r["story"]
    def normalized(text,mask=False):
        if mask:
            text=SURFACE.sub(" NUM ",text)
            text=re.sub(r"(?<![.?!] )\b[A-Z][a-z]+\b"," NAME ",text)
        return tuple(re.findall(r"\w+",text.casefold()))
    def grams(words):
        return {words[i:i+4] for i in range(max(0,len(words)-3))}
    exact=defaultdict(list); masked=defaultdict(list); inverse=defaultdict(list)
    for key,story in lookup.items():
        vals=normalized(story,True); gs=grams(vals)
        exact[normalized(story)].append(key);masked[vals].append(key)
        for g in gs:inverse[g].append((key,len(gs)))
    findings={}
    for row in rows:
        w=normalized(row["story"],True); gs=grams(w)
        hits=Counter(q for g in gs for q in inverse[g])
        near=[k for (k,n),seen in hits.items() if seen>=4 and 4*seen>=3*(len(gs)+n-seen)]
        z=dict(exact=exact[normalized(row["story"])],masked=masked[w],near=near[:12])
        if any(z.values()):findings[row["id"]]=z
    return dict(prior_rows=len(lookup),detected_overlap_rows=len(findings),findings=findings)


def load_panel(path,expected):
    raw=path.read_bytes()
    d=sha256(raw).hexdigest()
    if d!=expected or len(raw)>1_000_000:raise ValueError("panel hash changed")
    return json.loads(raw)["rows"]


def run(a):
    cpu=process_time()
    meta=None
    if a.inputs is None:
        raw=training_rows(a.seed,count=24,split="dev")
        rows=[{k:r[k] for k in ("id","parent","story","query","candidates")} for r in raw]
        gold=[{k:r[k] for k in ("id","parent","family","program","answer")} for r in raw]
    else:
        rows=load_panel(a.inputs,a.inputs_sha)
        gold=load_panel(a.key,a.key_sha)
        if len(rows)!=70:
            raise ValueError("independent unit panel requires 70 rows")
    if a.mode=="coverage":
        scorer=None
    elif a.mode=="lexical":
        from neural_unit_program_lexical import score_row
        scorer=score_row
    else:
        import torch
        from train_neural_unit_program_linker import load_linker,score_row
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        model,meta=load_linker(a.weights)
        if meta["seed"]!=a.seed:
            raise ValueError("checkpoint seed differs")
        scorer=lambda q:score_row(model,q)
    z=evaluate_panel(rows,gold,scorer)
    d=z["results"]["total"]
    overlap=panel_overlap(rows,a.seed) if a.inputs is not None else None
    z.update(mode=a.mode,config=meta,seed=a.seed,independent=a.inputs is not None,overlap=overlap,
             inputs_sha=a.inputs_sha,key_sha=a.key_sha,cpu_seconds=process_time()-cpu,
             weights_sha256=None if a.weights is None else sha256(a.weights.read_bytes()).hexdigest(),
             gate=(d["positive"]==60 and d["coverage"]>=58 and overlap["detected_overlap_rows"]==0 and all(
                 c["positive"]==12 and c["negative_rows"]==2 and c["coverage"]>=11
                 for k,c in z["results"].items() if k!="total"))
             if a.inputs is not None else d["positive"]>0 and 10*d["coverage"]>=9*d["positive"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps({k:z[k] for k in ("mode","results","gate","cpu_seconds")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1,choices=(1,))
    p.add_argument("--mode",choices=("coverage","lexical","trained"),required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--key",type=Path)
    p.add_argument("--inputs-sha")
    p.add_argument("--key-sha")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="trained") or (a.inputs is not None and not all(
            (a.key,a.inputs_sha,a.key_sha))):
        p.error("incomplete verified source configuration")
    run(a)
