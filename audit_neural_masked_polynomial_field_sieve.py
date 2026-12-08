"""Sealed full-set comparison using certified learned F17/F31 cell tables."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_masked_polynomial import interpret
from experimental_neural_masked_polynomial import solve_row
from learned_masked_polynomial_field_sieve import solve_field_sieve,load_field_tables
from train_value_support_verifier import atom


PIN="51d34f90adf4c220e13550968356794af227bfd7f9495c8999df9ccecb48e592"
MASK=re.compile(r"@([0-5])")


def gold(row):
    ids=sorted(map(int,MASK.findall(row["skeleton"])))
    if ids!=list(range(len(ids))) or not 1<=len(ids)<=6:
        raise ValueError("malformed independent masked row")
    obs=[(Q(p["x"]),Q(p["y"])) for p in row["observations"]]
    matches=[]
    for args in product(row["choices"],repeat=len(ids)):
        t=ast.parse(MASK.sub(lambda m:args[int(m[1])],row["skeleton"]),mode="eval").body
        if all(interpret(t,x)==y for x,y in obs):
            matches.append(list(args))
    status="none" if not matches else "unique" if len(matches)==1 else "ambiguous"
    return status,matches


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("unverified independent six-mask panel")
    rows=json.loads(raw)["rows"]
    if len(rows)!=18 or len({r["id"] for r in rows})!=18:
        raise ValueError("independent masked field panel inventory")
    if a.smoke:
        rows=[
            dict(id="toy-ambiguous",skeleton="((x @0 2) @1 2)",choices=["+","-","*"],status="ambiguous",
                 observations=[dict(x="2/4",y="1/2"),dict(x="-3",y="-3")],answers=[["+","-"],["-","+"]]),
            # Both exact powers still need a verifier with prime-divisible
            # first denominator; the field evidence must skip that anchor
            # rather than pretending it contributes a contradiction.
            dict(id="toy-skip-field",skeleton="(x @0 1)",choices=["+","-","*"],status="unique",
                 observations=[dict(x="1/17",y="1/17"),dict(x="2",y="2")],answers=[["*"]]),
            dict(id="toy-none",skeleton="(x @0 1)",choices=["+","-","*"],status="none",
                 observations=[dict(x="1",y="6"),dict(x="3",y="4")],answers=[]),
        ]
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    fit=json.loads(a.fit_result.read_text())
    if fit["config"]["seed"]!=a.seed or fit["results"]["incorrect"]!=0 or not fit["results"]["verified"]:
        raise ValueError("wrong or uncertified learned transition cells")
    tables=load_field_tables(a.tables,fit["tables_sha256"])
    methods=("exact_merge","learned_field_sieve")
    cases={str(n):{m:Counter() for m in methods} for n in (5,6)}
    if a.smoke:
        cases={"smoke":{m:Counter() for m in methods}}
    details=[]
    t=process_time()
    for i,row in enumerate(rows):
        status,answers=gold(row)
        if status!=row["status"] or sorted(answers)!=sorted(row["answers"]):
            raise ValueError("independent masked oracle mismatch "+row["id"])
        key="smoke" if a.smoke else str(len(MASK.findall(row["skeleton"])))
        item={}
        for m in methods[i%2:]+methods[:i%2]:
            start=perf_counter()
            z=(solve_row(row,backend,routes,method="memo",packed_compare=True,merge_equal=True,max_masks=6)
               if m=="exact_merge" else solve_field_sieve(row,backend,routes,tables,max_masks=6,observation_limit=2))
            dur=perf_counter()-start
            if z["status"]=="refused" and z["answers"]:
                raise ValueError("field stage exposed invalid partial proof")
            hit=z["status"]==status and sorted(z["answers"])==sorted(answers)
            unsafe=z["status"]!="refused" and not hit
            cases[key][m].update(n=1,exact=hit,unsafe=unsafe,wall_seconds=dur,refused=z["status"]=="refused")
            for n,v in z["proof"].items():
                if type(v) is int:
                    cases[key][m][n]+=v
            item[m]=dict(status=z["status"],reason=z.get("reason"),answers=z["answers"],seconds=dur,proof=z["proof"],exact=hit)
        details.append(dict(id=row["id"],expected=status,expected_answers=answers,modes=item))
        print(row["id"],status,*(item[m]["status"] for m in methods),flush=True)
    parity=all(d["modes"]["exact_merge"]["answers"]==d["modes"]["learned_field_sieve"]["answers"]
               and d["modes"]["exact_merge"]["status"]==d["modes"]["learned_field_sieve"]["status"] for d in details)
    gate=parity and all(x["n"]==x["exact"] and x["unsafe"]==0 for g in cases.values() for x in g.values())
    atom(a.out,dict(seed=a.seed,fixture_sha256=PIN,tables_sha256=fit["tables_sha256"],smoke=a.smoke,
                    parity=parity,gate=gate,results=cases,details=details,cpu_seconds=process_time()-t))
    if a.smoke and not gate:
        raise ValueError("learned field controls did not pass synthetic smoke")
    print(json.dumps(dict(gate=gate,results=cases)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("fixture","tables","fit_result","out"):
        p.add_argument("--"+n.replace("_","-"),type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())
