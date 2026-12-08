"""Measure fast-first fallback against always-wide solving on sealed cases."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from adaptive_neural_polynomial_equation import solve_adaptive
from audit_adaptive_rational_input import load_stack
from audit_neural_polynomial_equation import oracle,pack,roots_equal,substitute_matches
from experimental_neural_polynomial_equation import load_compiler,solve_equation
from learned_gauss_three import ERR
from train_value_support_verifier import atom
from vm_math_affine_neural_expression import parser_for
from vm_root_digit_policy import compile_policy,load_policy as load_digits


PANELS={
 "common":("tests/fixtures/vm_polynomial_pointer_equation_shared_controls.json","c63b6bcc63722c29fa2ddd7800175141d112ec843a53d9a015531a42aad5de93"),
 "stress":("tests/fixtures/vm_polynomial_pointer_equation_monic_held.json","4c628e26a46cd0298b83bec2487edbc9dc63c0976cef3eecffa6915fdc7e0641"),
 "guard":("tests/fixtures/vm_polynomial_pointer_equation_held.json","adb8a6b2de4e9420d5465c97cc0a6909754415c346e14699821891be227c992e"),
}
WORK=("compiler_alu","equation_alu","forward_alu","radical_alu","pointer_actions")


def panel(k):
    path,pin=PANELS[k]
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("adaptive proof fixture must be sealed")
    return json.loads(raw)["rows"]


def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    rows={k:panel(k) for k in PANELS}
    # Fix the stress rule before any attempt: only high common-scale side
    # of each independent equivalence pair, no selected results or fitting.
    rows["stress"]=[r for r in rows["stress"] if r.get("pair") and r["id"].endswith("-a")]
    rows["guard"]=[r for r in rows["guard"] if r["status"]=="refused"]
    if (len(rows["common"]),len(rows["stress"]),len(rows["guard"]))!=(16,7,6):
        raise ValueError("expected exact sealed slice counts")
    if a.smoke:
        rows={
            "common":[dict(id="toy-common",equation="x+5=8",status="unique",answer=["3"])],
            "stress":[dict(id="toy-scale",equation="30*(30*(30*(x*x-2*x+1)))=0",status="unique",answer=["1"])],
            "guard":[dict(id="toy-refusal",equation="x*x/(x+1)=7",status="refused",
                          reason="variable_denominator",answer=[])],
        }
    cases=[(k,x) for k,ls in rows.items() for x in ls]
    weights=Path(f"checkpoints/neural-poly-pointer-v1-local-{a.seed}-step350-weights.npz")
    dig=sha256(weights.read_bytes()).hexdigest()
    pinned=[r["weights"]["sha256"] for r in json.loads(Path("reports/neural-polynomial-pointer-checkpoints.json").read_text()) if r["arm"]=="local" and r["seed"]==a.seed]
    if pinned!=[dig]:
        raise ValueError("unverified trained compiler weights")
    compiler,_=load_compiler(weights)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    d,meta=load_digits(Path(f"checkpoints/neural-root-digit-fit-v1-{a.seed}-step300.npz"))
    if meta["seed"]!=a.seed:
        raise ValueError("different digit checkpoint seed")
    digit=compile_policy(d)
    syntax=parser_for(7 if a.seed==37 else 23)
    methods=("fixed30","adaptive")
    total={k:{m:Counter() for m in methods} for k in rows}
    results=[]
    t=process_time()
    for j,(group,item) in enumerate(cases):
        eq=item["equation"]
        status,answer,reason,trees=oracle(eq)
        if status!=item["status"] or reason!=item.get("reason") or not roots_equal(status,answer,item["answer"]):
            raise ValueError("reference label discrepancy")
        seed=int.from_bytes(sha256(("adaptive:"+item["id"]).encode()).digest()[:8],"little")
        z={}
        for m in methods[j%2:]+methods[:j%2]:
            started=perf_counter()
            if m=="fixed30":
                r=solve_equation(eq,syntax,compiler,backend,routes,width=30,trace_only=True,
                                 primitive_cross=True,monic_cross=True,root_choose=lambda x:digit[x],address_seed=seed)
            else:
                r=solve_adaptive(eq,syntax,compiler,backend,routes,root_choose=lambda x:digit[x],address_seed=seed)
            elapsed=perf_counter()-started
            st=r["status"]
            vals=pack(r)
            exact=st==status and roots_equal(status,vals,answer)
            if (st in ("refused","identity","none") and vals) or (vals and not r["forward_verified"]):
                raise ValueError("unsafe partial answer")
            if exact and vals and not substitute_matches(trees,vals,status):
                raise ValueError("held source substitution failed")
            proof=r["proof"]
            retry=r.get("retried",False)
            if retry:
                rec=r["attempts"][0]
                if (rec["reason"]!=ERR[-3] or rec["status"]!="refused" or rec["phase"] not in
                       ("compiler","equation","forward") or len(r["attempts"])!=2):
                    raise ValueError("unapproved fallback")
            used=r.get("attempt_totals",proof)
            counted=total[group][m]
            counted.update(cases=1,exact=exact,unsafe=not exact and st!="refused",retried=retry,wall_seconds=elapsed,
                           **{k:used.get(k,0) for k in WORK})
            z[m]=dict(status=st,answers=vals,reason=r["reason"],exact=exact,seconds=elapsed,
                      attempts=r.get("attempts"),used={k:used.get(k,0) for k in WORK})
        results.append(dict(id=item["id"],family=group,expected=status,modes=z))
        print(item["id"],status,*(z[m]["status"] for m in methods),flush=True)
    worse=[x["id"] for x in results if x["modes"]["fixed30"]["exact"] and not x["modes"]["adaptive"]["exact"]]
    gate=not worse and all(total[k]["adaptive"]["unsafe"]==0 for k in rows)
    gate=gate and total["common"]["adaptive"]["retried"]==0 and total["guard"]["adaptive"]["retried"]==0
    if a.smoke:
        gate=gate and all(total[k]["adaptive"]["exact"]==len(rows[k]) for k in rows) and total["stress"]["adaptive"]["retried"]==1
    out=dict(seed=a.seed,fixture_sha256={k:x[1] for k,x in PANELS.items()},weights_sha256=dig,
             gate=gate,lost=worse,results=total,details=results,cpu_seconds=process_time()-t)
    atom(a.out,out)
    if a.smoke and not gate:
        raise ValueError("adaptive entry did not pass synthetic integration")
    print(json.dumps(dict(gate=gate,lost=worse,results=total)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
