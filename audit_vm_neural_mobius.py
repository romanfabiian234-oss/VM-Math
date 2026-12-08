"""Matched independent audit for optional two-sided neural rational equations."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inverse import format_value, solve as old_inverse
from experimental_neural_mobius import solve
from learned_unary_rational import solve_signed
from portable_optimizer import public_model
from train_unary_rational import SignRole
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_mobius_oracle import classify


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    old_parser,b,ar,gate,selector,terminal=load_stack(a.stack,a.seed)
    old_role=SignRole().eval()
    old_role.load_state_dict(public_model(a.stack/f"neural-unary-rational-v1-{a.seed}-step400.npz")[0])
    signs=old_role.compiled()
    fit,k=load_policy(a.policy)
    if (k["seed"],k["arm"])!=(a.seed,"local"):
        raise ValueError("wrong frozen learned policy")
    parser=parser_for(7 if a.seed==37 else 23)
    raw=a.fixture.read_bytes(); p=json.loads(raw)
    if len(p)!=len({x["id"] for x in p}):
        raise ValueError("duplicate authored ID")
    ms=defaultdict(Counter);by=defaultdict(lambda:defaultdict(Counter));counts=Counter();details=[]
    start=process_time()
    for j,x in enumerate(p):
        eq=x["equation"]; expected=x["status"]=="unique"
        oracle=classify(eq)
        if (oracle["status"]=="unique")!=expected or expected and Fraction(x["answer"])!=Fraction(oracle["answer"]):
            raise ValueError(f"authored label mismatch at {x['id']}: {oracle}")
        opts=("inverse","affine","mobius"); opts=opts[j%3:]+opts[:j%3];m={}
        for kind in opts:
            t=perf_counter()
            if kind=="affine":
                z=solve_signed(eq,old_parser,signs,b,ar,gate,selector,terminal,width=24)
                status=z["status"];q=z["result"]
                ss,ns,ds=(None,None,None)
                if status==0 and q is not None:
                    _,s,n,d,*_=q["solved"];ss,ns,ds=s[0],n[0],d[0]
                v=format_value((ss,ns,ds)) if ns is not None else None
                accepted=v is not None;why=None
            else:
                z=(solve if kind=="mobius" else old_inverse)(eq,parser,fit,b,ar,width=24)
                status=z["status"];why=z.get("reason");v=z.get("answer")
                if v is None and z.get("value") is not None:
                    v=format_value(z["value"])
                accepted=status=="unique" and z["forward_verified"] is True
            sec=perf_counter()-t
            ok=bool(expected and accepted and v is not None and Fraction(v)==Fraction(x["answer"]))
            stat=dict(n=1,positive=int(expected),exact=int(ok),wrong_positive=int(expected and accepted and not ok),
                 unsafe_control_accept=int(not expected and accepted),refused_positive=int(expected and not accepted),
                 seconds=sec,arithmetic_calls=z.get("arithmetic_calls",0))
            for q in (ms[kind],by[x["family"]][kind]):q.update(stat)
            m[kind]=dict(**stat,status=status,reason=why,value=v)
        counts.update(extra_vs_affine=int(m["mobius"]["exact"] and not m["affine"]["exact"]),
                      lost_vs_affine=int(m["affine"]["exact"] and not m["mobius"]["exact"]))
        details.append(dict(id=x["id"],family=x["family"],ref=str(oracle["answer"]),ref_reason=oracle.get("reason"),modes=m))
        print(json.dumps([x["id"],*[m[k0]["status"] for k0 in ("inverse","affine","mobius")]]),flush=True)
    d=dict(seed=a.seed,fixture_sha=sha256(raw).hexdigest(),policy_sha=sha256(a.policy.read_bytes()).hexdigest(),
           results=ms,by_family=by,changes=counts,details=details,cpu_seconds=process_time()-start)
    atom(a.out,d);print(json.dumps({"results":ms,"changes":counts}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("fixture","policy","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
