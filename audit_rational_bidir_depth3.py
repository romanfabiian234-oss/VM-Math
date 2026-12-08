"""Offline independent closure for length-three goal search."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from audit_dmath_integer_router import load_backend
from audit_rational_bidir_search import encode,seal
from portable_optimizer import public_model
from rational_bidir_depth3 import FIRST,SECOND,LAST,search3
from train_four_op_register import Gate4
from train_rational_goal_proposal import oracle


def reachable(v):
    one={x for p in FIRST if (x:=oracle(v,p)) is not None}
    two={x for a in one for p in SECOND if (x:=oracle(v+(a,),p)) is not None}
    all_prior=set(v)|one|two|{Fraction(0)}
    # The final step sees only the latest intermediate plus an original.
    three={x for a in two for p in SECOND if (x:=oracle(v+(a,),p)) is not None and x not in all_prior}
    return one,two,three


def test_source():
    rng=Random(727355);keep=[];unsat=[];shorter=[];invalid=[];seen=set()
    while len(keep)<96:
        v=tuple(Fraction(rng.randint(-37,37),rng.randint(1,31)) for _ in range(3))
        if any(x==0 for x in v) or len(set(v))!=3 or v in seen:continue
        one,two,three=reachable(v)
        if not three:continue
        seen.add(v)
        want=rng.choice(sorted(three));keep.append((v,want,"verified"))
        if len(unsat)<24:
            miss=Fraction(rng.randrange(1,23),65521)
            if miss not in one|two|three|set(v):
                unsat.append((v,miss,"no_match"))
        if len(shorter)<20:
            z=next(iter(sorted(two-one-set(v)-{Fraction(0)})),None)
            if z is not None:shorter.append((v,z,"already_shorter"))
        if len(invalid)<12:
            invalid.append(((Fraction(0),v[1],v[2]),want,"outside_nonzero_scope"))
    assert len(unsat)==24 and len(shorter)==20 and len(invalid)==12
    return dict(exact_three=keep,no_match=unsat,scope=shorter+invalid+[(v,v[0],"already_shorter") for v,_,_ in keep[:8]])


def evaluate(backend,route,groups):
    out={}
    for k,data in groups.items():
        t=perf_counter()
        solved=search3(*encode(data),backend,route)
        sec=perf_counter()-t
        exact=0;false=0;attempts=[];status={}
        for (v,w,ref),item in zip(data,solved):
            found=item["status"];ok=ref==found
            status[found]=status.get(found,0)+1
            if found=="verified":
                a,b,c=item["plan"];r3=oracle(v,a)
                r4=None if r3 is None else oracle(v+(r3,),b)
                valid=r4 is not None and oracle(v+(r3,r4),c)==w
                false+=int(not valid);ok&=valid
            exact+=int(ok);attempts.append(item["attempted_instructions"])
        out[k]=dict(**seal(data),exact=exact,false_verified=false,status=status,wall_seconds=sec,
            max_attempted=max(attempts),sum_attempted=sum(attempts),max_exhaustive_with_shared_prefixes=6174)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--print-seals",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    cases=test_source()
    if a.print_seals:print(json.dumps({k:seal(d) for k,d in cases.items()},indent=2))
    else:
        out={}
        for seed in (37,83):
            path=a.stack/f"neural-four-op-register-v1-{seed}-step380.npz"
            s,cfg=public_model(path);net=Gate4().eval();net.load_state_dict(s)
            backend=load_backend(a.stack,seed)
            if cfg["seed"]!=seed or any(sha256((a.stack/k).read_bytes()).hexdigest()!=v for k,v in cfg["backend_weights"].items()):
                raise ValueError("wrong stack")
            out[str(seed)]=dict(route_sha256=sha256(path.read_bytes()).hexdigest(),results=evaluate(backend,net.compiled(),cases))
        print(json.dumps(out,indent=2,allow_nan=False))
