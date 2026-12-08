"""Diagnose bounded typed candidate coverage and equal-answer decoys before fitting."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from itertools import product
from pathlib import Path
import re
from time import process_time

from neural_unit_program_contract import (
    candidate_programs,evaluate,execute_candidate,identity,public_candidates,
)
from vm_unit_program_training_data import training_rows
from exact_units import U,spec

UNIT_WORDS={
    "mile":"mile miles mi", "hour":"hour hours hr hrs", "minute":"minute minutes min mins",
    "second":"second seconds sec secs","foot":"foot feet ft","dollar":"dollar dollars",
    "cent":"cent cents","item":"item items","dozen":"dozen dozens","percent":"percent percentage",
    "ratio":"ratio ratios",
}
ALIASES={u:canonical for canonical,forms in UNIT_WORDS.items() for u in forms.split()}
NAME=r"\b("+"|".join(sorted(ALIASES,key=len,reverse=True))+r")\b"
PAIR=re.compile(NAME+r"\s*(?:/|per)\s*"+NAME)
UNIT=re.compile(NAME)


def target_candidates(row):
    q=row["query"].casefold()
    compound=[f"{ALIASES[m[1]]}/{ALIASES[m[2]]}" for m in PAIR.finditer(q)]
    atoms=[ALIASES[m[1]] for m in UNIT.finditer(q)]
    return tuple(dict.fromkeys((*compound,*atoms)))


def dimension_scoped_targets(row,candidates):
    # Infer only a bounded unit candidate catalogue, never a chosen operation
    # or role. Candidate dimensions are public observations.
    literal=target_candidates(row); seen=set(literal)
    dims=[x["quantity"].dim for x in candidates.values() if x["quantity"] is not None]
    reachable=set(dims)
    for a,b in product(dims,repeat=2):
        reachable.add(tuple(i+j for i,j in zip(a,b,strict=True)))
        reachable.add(tuple(i-j for i,j in zip(a,b,strict=True)))
    # Keep literal evidence and compatible alternatives separate in metrics.
    # Add known canonical compound forms with distinct base dimensions only.
    scope=tuple(sorted(U))
    for u in (*scope,*(f"{a}/{b}" for a,b in product(scope,repeat=2) if U[a][0]!=U[b][0])):
        d=spec(u)[0]
        if d in reachable and u not in seen:
            seen.add(u)
            literal=(*literal,u)
    if len(literal)>48:
        raise ValueError("scoped target vocabulary over bound")
    return literal


def run(a):
    c=process_time();rows=training_rows(a.seed,count=a.parents,split=a.split)
    totals=defaultdict(Counter); details=[]
    for row in rows:
        cands=public_candidates(row)
        wanted=row["program"];key=identity(wanted)
        targets=dimension_scoped_targets(row,cands) if a.dimension_scoped else target_candidates(row)
        candidates=tuple(candidate_programs(row,targets))
        exact_options=[p for p in candidates if identity(p)==key] if wanted else []
        good=evaluate(row,wanted)
        if wanted is not None and not good["exact_answer"]:
            raise ValueError(f"frozen exact unit calculation disagrees: {row['id']}")
        options=[(p,execute_candidate(cands,p)) for p in candidates]
        legal=[(p,y) for p,y in options if y["status"]=="computed"]
        aliases=[p for p,y in legal if wanted is not None and y["answer"]==row["answer"] and
                 y["unit"]==wanted["unit"] and identity(p)!=key]
        x=dict(rows=1,positive=int(wanted is not None),exact_plan_covered=bool(exact_options),
               typed_programs=len(legal),target_options=len(targets),
               distinct_legal_plans=len(legal)>1,alias_forms=len(aliases),alias_rows=bool(aliases),
               unsupported_with_legal=int(wanted is None and bool(legal)))
        totals["total"].update(x);totals[row["family"]].update(x)
        details.append(dict(id=row["id"],counts=x))
    d=totals["total"]
    result=dict(results=totals,details=details,seed=a.seed,split=a.split,
                fixture_sha256=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                gate=d["positive"]>0 and 10*d["exact_plan_covered"]>=9*d["positive"],
                strategy="dimension_scoped" if a.dimension_scoped else "literal",
                cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps(totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--parents",type=int,default=24)
    p.add_argument("--split",choices=("train","dev"),default="dev")
    p.add_argument("--dimension-scoped",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
