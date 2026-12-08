"""Measure learned-ALU bidirectional search against completely offline references."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from audit_dmath_integer_router import load_backend
from portable_optimizer import public_model
from rational_bidir_search import FIRST,SECOND,search
from train_four_op_register import Gate4
from train_rational_goal_proposal import OPS,TAIL,WIDTH,oracle,target_map,tasks
from train_signed_register_route import arrays

assert FIRST==OPS and SECOND==TAIL


def cases():
    good=tasks(190509,192,31,9,set())
    rng=Random(190510);fail=[];easy=[];zero=[]
    for v,goal,_ in good[:32]:
        candidate=Fraction(rng.randint(1,31),65521)
        assert candidate not in target_map(v) and all(oracle(v,t)!=candidate for t in FIRST)
        fail.append((v,candidate,"no_match"))
    for v,g,_ in good[:12]:
        z=oracle(v,FIRST[0])
        if z and z not in v:
            easy.append((v,z,"already_one_step"))
    for v,g,_ in good[:12]:
        zero.append(((v[0],Fraction(0),v[2]),g,"outside_nonzero_scope"))
    return {"valid": [(v,t,"verified") for v,t,_ in good],"unreachable":fail,"scope":easy+zero}


def encode(rows):
    data=[]
    for v,target,_ in rows:
        inp=tuple((int(x<0),abs(x.numerator),x.denominator) for x in (*v,target))
        data.append((inp,()))
    return arrays(WIDTH,data)[:3]


def seal(rows):
    return dict(n=len(rows),inputs_sha256=sha256(b"".join(v.tobytes() for v in encode(rows))).hexdigest(),
                references_sha256=sha256(json.dumps([w for _,_,w in rows]).encode()).hexdigest())


def experiment(backend,routes,groups):
    out={}
    for k,rows in groups.items():
        t=perf_counter();actual=search(*encode(rows),backend,routes);s=perf_counter()-t
        if any(a["checked_instructions"]>38 for a in actual):raise ValueError("unexpected search cost")
        good=0;bad_plan=0
        for (v,g,expected),a in zip(rows,actual):
            correct=a["status"]==expected
            if a["status"]=="verified":
                first,second=a["plan"]
                r=oracle(v,first)
                if r is None or oracle(v+(r,),second)!=g:bad_plan+=1;correct=False
            good+=int(correct)
        out[k]=dict(**seal(rows),exact=good,wrong_verified_plan=bad_plan,
                    max_attempted_operations=max(a["checked_instructions"] for a in actual),
                    total_attempted_operations=sum(a["checked_instructions"] for a in actual),
                    wall_seconds=s)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--print-seals",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);data=cases()
    if a.print_seals:print(json.dumps({k:seal(d) for k,d in data.items()},indent=2))
    else:
        out={}
        for seed in (37,83):
            w=a.stack/f"neural-four-op-register-v1-{seed}-step380.npz"
            s,meta=public_model(w);model=Gate4().eval();model.load_state_dict(s)
            backend=load_backend(a.stack,seed)
            if meta["seed"]!=seed or any(sha256((a.stack/k).read_bytes()).hexdigest()!=v for k,v in meta["backend_weights"].items()):
                raise ValueError("wrong learned checkpoint lineage")
            out[str(seed)]=dict(route_sha256=sha256(w.read_bytes()).hexdigest(),results=experiment(backend,model.compiled(),data))
        print(json.dumps(out,indent=2,allow_nan=False))
