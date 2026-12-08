"""Score frozen policies on independent typed systems never used in fitting."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,reference,unpack
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import START_WIDTH,admitted,code_seal,model_picker,unit_first
from pivot_risk_model import FEATURE_DIM,PivotRisk,select_height
from portable_optimizer import public_model
from train_value_support_verifier import atom,document_hash


def seal(raw):
    d=json.loads(raw)
    if len(d)!=8 or len({r["id"] for r in d})!=8:raise ValueError("eight unique independent IDs required")
    src=[]
    for k in d:
        a=tuple(tuple(Q(v) for v in r) for r in k["matrix"]);n=len(a)
        if not 4<=n<=6 or not all(len(r)==n+1 for r in a) or not admitted(a,START_WIDTH):
            raise ValueError("out of independent scope")
        expected=reference(a);status=expected[0]
        truth=tuple(Q(z) for z in k["answer"]) if k["answer"] is not None else None
        if status!=k["status"] or status=="unique" and truth!=tuple(r[-1] for r in expected[-1]):
            raise ValueError(("independent authored key differs",k["id"]))
        if status!="unique" and truth is not None:raise ValueError("nonunique cases do not have one answer")
        outside=bool(truth and any(max(abs(x.numerator).bit_length(),x.denominator.bit_length())>START_WIDTH for x in truth))
        src.append((k["id"],a,status,truth,outside))
    a=document_hash([(i,[[str(v) for v in r] for r in m],k,[str(x) for x in s] if s else None,o) for i,m,k,s,o in src])
    return src,dict(fixture_sha=sha256(raw).hexdigest(),reference_seal=a,n=len(src))


def run(a,records,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    _,b,ar,*_=load_stack(a.stack,a.seed)
    policy={"unit_first":None,"height":select_height};weights={}
    for mode,ck in (("rank_cost",a.rank),("completion",a.completion)):
        m=PivotRisk(FEATURE_DIM).eval();q,k=public_model(ck)
        if (k["seed"],k["arm"],k["code"])!=(a.seed,mode,code_seal()):raise ValueError("model contract during independent assessment")
        m.load_state_dict(q);policy[mode]=model_picker(m);weights[mode]=sha256(ck.read_bytes()).hexdigest()
    groups=defaultdict(Counter);detail=[]
    for i,x,key,sol,outside in records:
        r={};arr=packed(x,START_WIDTH)
        for k,sel in policy.items():
            t=perf_counter();z=gauss(*arr,b,ar,unit_first,state_select=sel);tm=perf_counter()-t
            proof=verify(arr,z);complete=z["status"] in ("unique","infinite","none")
            hit=bool(proof["ok"] and complete and key==z["status"] and
                     (sol is None or tuple(a[-1] for a in unpack(z["final"]))==sol))
            counts=groups[k];counts["n"]+=1;counts["exact_completed"]+=int(hit);counts[z["status"]]+=1
            counts["uncertified_completed"]+=int(complete and not hit)
            counts["correct_overwidth_refusal"]+=int(outside and not complete and proof["ok"])
            counts["calls"]+=z["calls"];counts["seconds"]+=tm
            r[k]=dict(status=z["status"],approved=bool(proof["ok"]),complete_exact=hit,elapsed=tm,calls=z["calls"])
        detail.append(dict(case=i,truth_class=key,overwidth_answer=outside,policies=r))
        print(json.dumps([i,*[z["status"] for z in r.values()]]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=h,weights=weights,counts=groups,details=detail,cpu_seconds=process_time()-c))
    print(json.dumps(groups))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--fixture",required=True,type=Path);p.add_argument("--seal",action="store_true")
    p.add_argument("--seed",type=int,choices=(37,83))
    for k in ("out","rank","completion"):p.add_argument("--"+k,type=Path)
    a=p.parse_args();q,h=seal(a.fixture.read_bytes())
    if a.seal:print(json.dumps(h))
    elif any(v is None for v in (a.seed,a.out,a.rank,a.completion)):p.error("both arms required")
    else:run(a,q,h)
