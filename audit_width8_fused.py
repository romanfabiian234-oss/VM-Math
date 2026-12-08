"""Paired, verified replay of the optional fused learned row scratch path."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed, reference
from audit_width8_transfer import authored
from learned_gauss_width_shadow import gauss_shadow_receipt
from pivot_risk_experiment import admitted, source_seal, unit_first
from train_value_support_verifier import atom
from width8_fused_data import cases, mechanism
from width_scheduler_experiment import VALID, outcome


def panel(a):
    if a.panel == "mechanism":
        return list(mechanism())
    if a.panel == "independent":
        return authored(a.fixture)[0]
    return cases(a.panel)


def audit(a, data):
    from width8_fused_certificate import verify
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    _, b, ar, *_ = load_stack(a.stack, a.seed)
    t = process_time()
    modes = [('strict',None),('scratch30',30),('scratch40',40),('scratch48',48)]
    metrics = defaultdict(Counter)
    by_family = defaultdict(lambda: defaultdict(Counter))
    details = []
    for j,(ident,family,rows) in enumerate(data):
        if not admitted(rows,24):
            raise ValueError(f"invalid predeclared input: {ident}")
        x, ref = packed(rows,24), reference(rows)
        obs = {}
        for mode, scratch in modes[j%len(modes):]+modes[:j%len(modes)]:
            before = perf_counter()
            z = gauss_shadow_receipt(*x,b,ar,unit_first,max_size=8,cap=30,scratch_cap=scratch)
            elapsed = perf_counter()-before
            p = verify(x,z,max_size=8,scratch_cap=scratch)
            math = outcome(z)
            exact = bool(p["ok"] and z["status"] == ref[0] and (
                ref[0] == "none" or math is not None and math[-1] == ref[-1]))
            events = z.get("scratch_events",[])
            attempted = sum(len(k["lanes"]) for k in events)
            recovered = sum(int(q == 1) for k in events for q in k["codes"])
            counts = z.get("scratch_costs",{})
            hit = dict(n=1,exact=int(exact),certified=int(p["ok"]),calls=z["calls"],
                       seconds=elapsed, attempted=attempted, recovered=recovered,
                       failed_output=int(z["status"] in VALID and not exact),
                       false_certified_output=int(p["ok"] and z["status"] in VALID and not exact),
                       uncertified=int(not p["ok"]),promoted=int(bool(z["promotions"])),
                       scratch_subtract=counts.get("scratch_subtract",0),
                       scratch_wide_products=counts.get("wide_bit_products",0))
            for g in (metrics[mode],by_family[family][mode]):
                g.update(hit)
            obs[mode] = dict(**hit,status=z["status"],failure=z["failure"],width=z["width"],
                             diagnostic=p.get("diagnostic"))
        for mode,p in obs.items():
            q = obs["strict"]
            for g in (metrics[mode],by_family[family][mode]):
                g["only_fused"] += int(p["exact"] and not q["exact"])
                g["lost_baseline"] += int(q["exact"] and not p["exact"])
                if q["exact"] and p["exact"]:
                    g["joint_n"] += 1
                    g["joint_calls"] += p["calls"]
                    g["joint_seconds"] += p["seconds"]
                if p["exact"] and not q["exact"] and not ident.endswith("-scaled"):
                    g["only_fused_original"] += 1
        details.append(dict(id=ident,family=family,reference=ref[0],policies=obs))
        print(json.dumps([ident,*[obs[k]["status"] for k,_ in modes],
                          [obs[k]["certified"] for k,_ in modes]],default=int),flush=True)
    out = dict(seed=a.seed,panel=a.panel,n=len(data),seal=source_seal(data),results=metrics,
               groups=by_family,details=details,code_hashes={
                   p:sha256(Path(p).read_bytes()).hexdigest() for p in
                   ("width8_fused_certificate.py","fused_row_scratch.py","width_receipt_kernel.py",
                    "learned_gauss_width_shadow.py","width8_fused_data.py")},
               cpu_seconds=process_time()-t)
    atom(a.out,out)
    print(json.dumps(metrics))
    if any(x["uncertified"] or x["false_certified_output"] for x in metrics.values()):
        raise ValueError("independent certificate failed; evidence saved")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',choices=('mechanism','train','held','independent'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),default=37)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--stack',type=Path,default=Path('checkpoints'))
    p.add_argument('--fixture',type=Path,default=Path('tests/fixtures/width8_independent.json'))
    p.add_argument('--out',type=Path)
    p.add_argument('--seal',action='store_true')
    a=p.parse_args(); data=panel(a)
    if a.seal:
        print(json.dumps(dict(panel=a.panel,n=len(data),seal=source_seal(data))))
    elif a.out:
        audit(a,data)
    else:
        p.error('--out required')
