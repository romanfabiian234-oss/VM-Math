"""Measure reuse of verified x-free subexpressions in original root replay."""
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


PANELS={
 "width":("tests/fixtures/vm_polynomial_pointer_equation_width_held.json","78dc0a2a3fe726fe11162b2481d29a7fab005327dd3a7f15fcf5e953d7e43711"),
 "shared":("tests/fixtures/vm_polynomial_pointer_equation_shared_controls.json","c63b6bcc63722c29fa2ddd7800175141d112ec843a53d9a015531a42aad5de93"),
}


def panel(name):
    path,pin=PANELS[name]
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("sealed cache panel was changed")
    return json.loads(raw)["rows"]


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    broad=panel("width")
    rows={
        "stress":[r for r in broad if r.get("pair") and r["id"].endswith("-a")],
        "control":[r for r in broad if not r.get("pair")]+panel("shared")[:4],
    }
    if list(map(len,rows.values()))!=[8,8]:
        raise ValueError("unexpected independent cache slices")
    if a.smoke:
        rows={
            "stress":[dict(id="toy-radical",equation="(2*3)*(x*x-3)=0",status="two_irrational",
                           answer=[["0","-1","3"],["0","1","3"]])],
            "control":[dict(id="toy-linear",equation="(4+2)*(x-1)=0",status="unique",answer=["1"]),
                       dict(id="toy-domain",equation="x*x/(x-x)=1",status="refused",reason="division_by_zero",answer=[])],
        }
    inventory=[(k,r) for k,z in rows.items() for r in z]
    weights=Path(f"checkpoints/neural-poly-pointer-v1-local-{a.seed}-step350-weights.npz")
    sha=sha256(weights.read_bytes()).hexdigest()
    expected=[x["weights"]["sha256"] for x in json.loads(
        Path("reports/neural-polynomial-pointer-checkpoints.json").read_text()) if x["arm"]=="local" and x["seed"]==a.seed]
    if expected!=[sha]:
        raise ValueError("unverified compiler weights")
    model,_=load_compiler(weights)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    root,meta=load_digits(Path(f"checkpoints/neural-root-digit-fit-v1-{a.seed}-step300.npz"))
    if meta["seed"]!=a.seed:
        raise ValueError("incorrect root policy seed")
    digits=compile_policy(root)
    syntax=parser_for(7 if a.seed==37 else 23)
    modes=("uncached","cached")
    sums={p:{m:Counter() for m in modes} for p in rows}
    details=[];t=process_time()
    for j,(group,row) in enumerate(inventory):
        eq=row["equation"];status,expected,reason,trees=oracle(eq)
        if status!=row["status"] or reason!=row.get("reason") or not roots_equal(status,expected,row["answer"]):
            raise ValueError("sealed labels do not match independent reference")
        here={}
        seed=int.from_bytes(sha256(("cache-proof:"+row["id"]).encode()).digest()[:8],"little")
        for m in modes[j%2:]+modes[:j%2]:
            started=perf_counter()
            o=solve_equation(eq,syntax,model,backend,routes,width=30,trace_only=True,primitive_cross=True,monic_cross=True,
                             address_seed=seed,root_choose=lambda r:digits[r],cache_constants=m=="cached")
            elapsed=perf_counter()-started
            complete=o["status"];got=pack(o);proof=o["proof"]
            if (got and not o["forward_verified"]) or (complete in ("refused","identity","none") and got):
                raise ValueError("unsafe or partial answer")
            exact=complete==status and roots_equal(status,expected,got)
            if exact and got and not substitute_matches(trees,got,status):
                raise ValueError("independent original expression substitution failed")
            wrong=complete!="refused" and not exact
            sums[group][m].update(n=1,exact=exact,unsafe=wrong,wall_seconds=elapsed,
                                  forward_alu=proof["forward_alu"],compiler_alu=proof["compiler_alu"],
                                  root_alu=proof["equation_alu"],skipped=proof.get("cached_forward_nodes",0))
            here[m]=dict(status=complete,reason=o["reason"],answer=got,exact=exact,seconds=elapsed,proof=proof)
        details.append(dict(id=row["id"],group=group,expected=status,modes=here))
        print(row["id"],status,*(here[m]["status"] for m in modes),flush=True)
    parity=all(all(x["modes"]["uncached"][k]==x["modes"]["cached"][k] for k in ("status","reason","answer")) for x in details)
    gate=parity and all(sums[p]["cached"]["unsafe"]==0 for p in rows)
    gate=gate and sums["stress"]["cached"]["forward_alu"]<sums["stress"]["uncached"]["forward_alu"]
    if a.smoke:
        gate=gate and all(sums[p]["cached"]["exact"]==len(rows[p]) for p in rows)
    atom(a.out,dict(seed=a.seed,checkpoint_sha256=sha,fixture_sha256={k:x[1] for k,x in PANELS.items()},
                    parity=parity,gate=gate,results=sums,details=details,cpu_seconds=process_time()-t))
    if a.smoke and not gate:
        raise ValueError("constant certificate smoke failed")
    print(json.dumps(dict(gate=gate,parity=parity,results=sums)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())
