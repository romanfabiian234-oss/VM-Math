"""Sealed comparison of integer-only scaling and a certified rational monic attempt."""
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


def audit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    raw=a.fixture.read_bytes()
    seal=sha256(raw).hexdigest()
    if a.expect_sha!=seal:
        raise ValueError("compiled equation monic panel was not sealed")
    rows=json.loads(raw)["rows"]
    if (len({r["id"] for r in rows})!=len(rows) or not rows or
            (not a.smoke and len(rows)<16)):
        raise ValueError("width panel not sufficiently broad")
    index=[x["weights"] for x in json.loads(a.manifest.read_text()) if x["arm"]=="local" and x["seed"]==a.seed]
    digest=sha256(a.compiler.read_bytes()).hexdigest()
    if len(index)!=1 or index[0]["sha256"]!=digest or index[0]["bytes"]!=a.compiler.stat().st_size:
        raise ValueError("compiler is not the sealed learned policy")
    compiler,_=load_compiler(a.compiler)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    rawdigits,meta=load_digits(a.digits)
    if meta["seed"]!=a.seed:
        raise ValueError("incorrect digit policy")
    digit=compile_policy(rawdigits)
    syntax=parser_for(7 if a.seed==37 else 23)
    rows_out=[]
    methods=("primitive","monic")
    total={m:Counter() for m in methods}
    t=process_time()
    for j,row in enumerate(rows):
        text=row["equation"]
        state,expected,why,trees=oracle(text)
        if state!=row["status"] or not roots_equal(state,expected,row["answer"]) or why!=row.get("reason"):
            raise ValueError("sealed labels disagree with independent equation oracle "+row["id"])
        here={}
        sid=int.from_bytes(sha256(("monic:"+row["id"]).encode()).digest()[:8],"little")
        for m in methods[j%2:]+methods[:j%2]:
            start=perf_counter()
            z=solve_equation(text,syntax,compiler,backend,routes,width=a.width,root_choose=lambda x:digit[x],
                             address_seed=sid,trace_only=True,primitive_cross=True,monic_cross=m=="monic")
            seconds=perf_counter()-start
            got=pack(z)
            if got and not z["forward_verified"] or z["status"] in ("refused","identity","none") and got:
                raise ValueError("partial or uncertified root")
            good=z["status"]==state and roots_equal(state,expected,got)
            if good and got and not substitute_matches(trees,got,state):
                raise ValueError("independent source substitution disagrees")
            wrong=z["status"]!="refused" and not good
            c=total[m]
            c.update(n=1,exact=good,unsafe=wrong,refused=z["status"]=="refused",solver_wall_seconds=seconds,
                     root_alu=z["proof"]["equation_alu"],forward_alu=z["proof"]["forward_alu"])
            rec=z["proof"].get("monic")
            if rec:
                c["monic_"+rec["status"]]+=1
                for k in ("divide_calls","multiply_calls","reconstructed"):
                    c[k]+=rec.get(k,0)
            here[m]=dict(status=z["status"],stage=z.get("failure_stage"),reason=z["reason"],
                         answers=got,exact=good,unsafe=wrong,seconds=seconds,proof=z["proof"])
        rows_out.append(dict(id=row["id"],family=row["family"],expected=state,pair=row.get("pair"),
                             expected_roots=expected,modes=here))
        print(row["id"],*(here[m]["status"] for m in methods),flush=True)
    groups={}
    for d in rows_out:
        if d["pair"] and d["expected"]!="refused":
            groups.setdefault(d["pair"],[]).append(d)
    pairs={m:sum(all(d["modes"][m]["exact"] for d in g) for g in groups.values()) for m in methods}
    gained=[d["id"] for d in rows_out if not d["modes"]["primitive"]["exact"] and d["modes"]["monic"]["exact"]]
    lost=[d["id"] for d in rows_out if d["modes"]["primitive"]["exact"] and not d["modes"]["monic"]["exact"]]
    gate=(not lost and total["monic"]["unsafe"]==0 and
          (total["monic"]["exact"]==len(rows) if a.smoke else 10*pairs["monic"]>=9*len(groups)))
    out=dict(seed=a.seed,width=a.width,fixture_sha256=seal,compiler_sha256=digest,gate=gate,
             pairs=pairs,pair_count=len(groups),gained=gained,lost=lost,results=total,details=rows_out,
             cpu_seconds=process_time()-t)
    atom(a.out,out)
    if a.smoke and not gate:
        raise ValueError("monic full entry smoke failed")
    print(json.dumps(dict(gate=gate,pairs=pairs,gained=gained,lost=lost,results=total)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("fixture","compiler","digits","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--manifest",type=Path,default=Path("reports/neural-polynomial-pointer-checkpoints.json"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--width",type=int,choices=(24,30),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())
