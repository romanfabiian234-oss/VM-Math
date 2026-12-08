"""Matched width/normalization study on sealed large polynomial equations."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_polynomial_equation import oracle,pack,roots_equal,substitute_matches
from experimental_neural_polynomial_equation import load_compiler,solve_equation
from train_value_support_verifier import atom
from vm_math_affine_neural_expression import parser_for
from vm_root_digit_policy import compile_policy,load_policy as load_digits


MODES={
    "legacy24":dict(width=24),
    "trace24":dict(width=24,trace_only=True),
    "primitive24":dict(width=24,trace_only=True,primitive_cross=True),
    "trace30":dict(width=30,trace_only=True),
    "primitive30":dict(width=30,trace_only=True,primitive_cross=True),
}


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    raw=a.fixture.read_bytes()
    seal=sha256(raw).hexdigest()
    if seal!=a.expect_sha:
        raise ValueError("width panel seal")
    rows=json.loads(raw)["rows"]
    if len({x["id"] for x in rows})!=len(rows) or (not a.smoke and len(rows)<16):
        raise ValueError("missing independent width coverage")
    recs=[x["weights"] for x in json.loads(a.manifest.read_text()) if x["seed"]==a.seed and x["arm"]=="local"]
    digest=sha256(a.compiler.read_bytes()).hexdigest()
    if len(recs)!=1 or recs[0]["sha256"]!=digest or recs[0]["bytes"]!=a.compiler.stat().st_size:
        raise ValueError("published frozen pointer weights did not match")
    model,_=load_compiler(a.compiler)
    _,b,r,*_=load_stack(a.stack,a.seed)
    digit,meta=load_digits(a.digits)
    if meta["seed"]!=a.seed:
        raise ValueError("incorrect root policy")
    table=compile_policy(digit)
    syntax=parser_for(7 if a.seed==37 else 23)
    modes=tuple(MODES)
    total={mode:Counter() for mode in modes}
    details=[]
    t=process_time()
    for j,row in enumerate(rows):
        e=row["equation"];status,expected,reason,trees=oracle(e)
        if status!=row["status"] or reason!=row.get("reason") or not roots_equal(status,expected,row["answer"]):
            raise ValueError("sealed reference does not match independent oracle "+row["id"])
        sid=int.from_bytes(sha256(("width:"+row["id"]).encode()).digest()[:8],"little")
        result={}
        for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
            s=perf_counter()
            o=solve_equation(e,syntax,model,b,r,root_choose=lambda x:table[x],address_seed=sid,**MODES[mode])
            sec=perf_counter()-s
            got=pack(o); state=o["status"]
            if (got and not o["forward_verified"]) or (state in ("refused","identity","none") and got):
                raise ValueError("partial or unverified roots")
            hit=state==status and roots_equal(status,got,expected)
            wrong=not hit and state!="refused"
            if hit and got and not substitute_matches(trees,got,status):
                raise ValueError("independent source replay disagrees "+row["id"])
            q=o["proof"]
            total[mode].update(total=1,exact=hit,wrong=wrong,refused=state=="refused",
                solver_wall=sec,compiler_alu=q["compiler_alu"],equation_alu=q["equation_alu"],forward_alu=q["forward_alu"],
                primitive_scaled=q.get("primitive",{}).get("status")=="scaled",
                gcd_calls=q.get("primitive",{}).get("gcd_calls",0))
            result[mode]=dict(state=state,reason=o["reason"],stage=o.get("failure_stage"),exact=hit,wrong=wrong,
                              answer=got,wall=sec,proof=q)
        details.append(dict(id=row["id"],pair=row.get("pair"),family=row["family"],modes=result))
        print(row["id"],*(result[m]["state"] for m in modes),flush=True)
    same24=all((d["modes"]["legacy24"]["state"],d["modes"]["legacy24"]["reason"],
                d["modes"]["legacy24"]["answer"],d["modes"]["legacy24"]["proof"]["pointer_actions"])
            ==(d["modes"]["trace24"]["state"],d["modes"]["trace24"]["reason"],
                d["modes"]["trace24"]["answer"],d["modes"]["trace24"]["proof"]["pointer_actions"])
               for d in details)
    # Partial refusal accounting may expose a different count, so also
    # compare answer/status/reason independently from proof counter parity.
    same24_results=all(all(d["modes"]["legacy24"][k]==d["modes"]["trace24"][k] for k in ("state","reason","answer"))
                       for d in details)
    retained={mode:all(not d["modes"]["legacy24"]["exact"] or d["modes"][mode]["exact"] for d in details) for mode in modes}
    groups={}
    if not a.smoke:
        for d in details:
            if d["pair"]:
                groups.setdefault(d["pair"],[]).append(d)
    pair_results={mode:sum(all(x["modes"][mode]["exact"] for x in z) for z in groups.values()) for mode in modes}
    gate=(same24_results and retained["primitive30"] and total["primitive30"]["wrong"]==0
          and (all(total[m]["exact"]==len(rows) for m in modes) if a.smoke else 10*pair_results["primitive30"]>=9*len(groups)))
    atom(a.out,dict(seed=a.seed,fixture_sha256=seal,compiler_sha256=digest,results=total,details=details,
                    gate=gate,exact_24_parity=same24_results,trace_counter_parity=same24,retained=retained,
                    pair_count=len(groups),exact_pairs=pair_results,cpu_seconds=process_time()-t))
    if a.smoke and not gate:
        raise ValueError("width integration smoke did not pass")
    print(json.dumps(dict(gate=gate,exact_pairs=pair_results,results=total)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("fixture","compiler","digits","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--manifest",type=Path,default=Path("reports/neural-polynomial-pointer-checkpoints.json"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
