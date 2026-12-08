"""Actual 7–8-variable execution and certificate transfer, not just gate classification."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_gauss_receipts import exact_wire
from audit_learned_scaled_gauss import packed,reference,unpack
from learned_gauss_width_shadow import gauss_receipt
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,source_seal,unit_first
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_value_support_verifier import atom
from width_scheduler_experiment import VALID,outcome

MODES=("unit","recurrent","receipt")


def demo_cases():
    words=[]
    for n in (7,8):
        for f in ("unique","dependent","inconsistent","width_stop"):
            A=[[Q(j==i) for j in range(n)]+[Q(i+1)] for i in range(n)]
            if f=="unique":
                for j in range(1,n):A[j][j-1]=Q(1,2);A[j][-1]+=Q(j,2)
            elif f in ("dependent","inconsistent"):
                A[-1]=[2*z for z in A[0]]
                if f=="inconsistent":A[-1][-1]+=1
            else:
                A[0][1]=Q(1<<17);A[1][0]=Q((1<<15)+1)
                A[0][-1]=Q(1);A[1][-1]=A[1][0]
            words.append((f"w8-smoke/{n}/{f}",f,tuple(map(tuple,A[::-1]))))
    return words


def authored(p):
    raw=p.read_bytes();d=json.loads(raw);seq=[]
    if len({x["id"] for x in d})!=len(d) or not d:raise ValueError("independent IDs must be unique")
    for q in d:
        a=tuple(tuple(map(Q,row)) for row in q["matrix"])
        if not 7<=len(a)<=8 or any(len(r)!=len(a)+1 for r in a):raise ValueError("independent input shape")
        if not admitted(a,24):raise ValueError("too-wide independent input")
        z=reference(a)
        if q["status"]!=z[0] or z[0]=="unique" and (tuple(r[-1] for r in z[-1])!=tuple(Q(v) for v in q["answer"])):
            raise ValueError("independent key mismatch "+q["id"])
        seq.append((q["id"],"authored",a))
    return seq,sha256(raw).hexdigest()


def load(a):
    ck=a.stack/f"neural-pivot-scale-v2-{a.seed}-recurrent-step520.npz"
    w,c=public_model(ck)
    if (c["seed"],c["mode"],c["max_fit_n"])!=(a.seed,"recurrent",3):raise ValueError("unexpected frozen policy")
    m=PivotModel().eval();m.load_state_dict(w)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    return (b,ar),m.selector("recurrent"),sha256(ck.read_bytes()).hexdigest()


def normalized_certificate(x,z,ref):
    p=verify(x,z,max_size=8)
    o=outcome(z);ok=bool(p["ok"] and z["status"]==ref[0])
    # RREF rows and witness can legitimately differ by a nonzero scaling or
    # permutation in an inconsistent system. Full verifier proves that case.
    if ok and ref[0]!="none":
        ok=o is not None and o[-1]==ref[-1]
    return p,ok


def run(a,seq,ext):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    core,rho,ck=load(a);t=process_time();details=[];out=defaultdict(Counter);family=defaultdict(lambda:defaultdict(Counter))
    for j,(i,f,r) in enumerate(seq):
        if not admitted(r,24):raise ValueError("out-of-width test should be explicit, not clipped")
        x=packed(r,24);key=reference(r);res={};times=defaultdict(list)
        for rep in range(a.repeats):
            ordered=MODES[(j+rep)%3:]+MODES[:(j+rep)%3]
            for mode in ordered:
                before=perf_counter()
                if mode=="receipt":z=gauss_receipt(*x,*core,rho,cap=30,max_size=8)
                else:z=gauss(*x,*core,unit_first if mode=="unit" else rho,promote_to=30,max_size=8)
                times[mode].append(perf_counter()-before)
                if not rep:res[mode]=z
                elif not exact_wire(res[mode],z):raise ValueError("nonreproducible width8 state")
        learned_same=exact_wire(res["recurrent"],res["unit"]);receipt_same=exact_wire(res["recurrent"],res["receipt"])
        pp={}
        for mode,z in res.items():
            proof,exact=normalized_certificate(x,z,key)
            stat=dict(dimension=len(r),solved=exact,certified=bool(proof["ok"]),status=z["status"],rank=z["rank"],
                      augmented_rank=z["augmented_rank"],pivot_columns=z["pivot_columns"],witness=z["witness"],
                      first_failure=z["failure"],calls=z["calls"],replayed=sum(j["reused"] for j in z.get("receipt_events",[])),
                      median_wall=median(times[mode]),diagnostic=proof.get("diagnostic"))
            pp[mode]=stat
            for g in (out[mode],family[f][mode]):
                g["n"]+=1;g["exact"]+=int(exact);g["certified"]+=int(proof["ok"]);g["calls"]+=z["calls"]
                g["reused"]+=stat["replayed"];g["wall_sum_of_medians"]+=stat["median_wall"]
                g["uncertified_completed"]+=int(z["status"] in VALID and not exact)
                g["promoted"]+=int(bool(z["promotions"]))
        details.append(dict(id=i,family=f,reference=key[0],learned_equal_to_unit=learned_same,
                            receipt_equal_to_recurrent=receipt_same,policies=pp))
        print(json.dumps([i,key[0],*[pp[k]["status"] for k in MODES],learned_same,receipt_same]),flush=True)
    out0=dict(seed=a.seed,seal=source_seal(seq),independent_sha=ext,model_sha=ck,n=len(seq),repeats=a.repeats,
              results=out,groups=family,details=details,
              recurrent_byte_matches=sum(x["learned_equal_to_unit"] for x in details),
              receipt_byte_matches=sum(x["receipt_equal_to_recurrent"] for x in details),
              cpu_seconds=process_time()-t)
    atom(a.out,out0)
    print(json.dumps({k:{"n":x["n"],"exact":x["exact"],"verified":x["certified"],"calls":x["calls"]} for k,x in out.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--repeats",type=int,choices=(1,2,3),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--fixture",type=Path)
    p.add_argument("--probe",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    if a.fixture:d,ext=authored(a.fixture)
    elif a.probe:d=demo_cases();ext=None
    else:
        from width8_data import cases
        d=cases();ext=None
    if a.seal:print(json.dumps(dict(n=len(d),seal=source_seal(d),fixture_sha=ext)))
    elif a.out:run(a,d,ext)
    else:p.error("--out required")
