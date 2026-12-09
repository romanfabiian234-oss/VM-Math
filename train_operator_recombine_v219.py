"""Recombine known operation choices inside new decomposed or joint plans."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from experiment_queue import atomic,read
from train_two_entity_event_edges_v217 import generate,train
def cohort():
    known=tuple((i,j) for i in range(3) for j in range(3) if i!=j)
    new=tuple((i,i) for i in range(3))
    a={"fit":generate("fit",440,21907,known),
       "known":generate("fit",90,21909,known),
       "unseen":generate("fit",100,21913,new)}
    old={x[0] for x in generate("fit",400,21731)+generate("held",100,21773)+generate("fit",128,21809)+generate("held",128,21809)}
    assert all(not (old & {r[0] for r in z}) for z in a.values())
    sets=[{x[0] for x in rows} for rows in a.values()];assert all(not (x&y) for i,x in enumerate(sets) for y in sets[i+1:])
    d={}
    for key,ds in a.items():
        fam=Counter(g[1]%9 for r in ds for g in r[3])
        assert set(fam)=={3*i+j for i,j in (new if key=="unseen" else known)}
        d[key]={"groups":len(ds),"operator_matrix":fam,"seal":sha256(json.dumps(ds).encode()).hexdigest()}
    return a,d
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,choices=(1,),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=("joint","factor"));p.add_argument("--seed",type=int,choices=(37,83))
    a=p.parse_args()
    ds,summary=cohort()
    receipt=dict(admitted=True,splits=json.loads(json.dumps(summary)))
    if not a.arm:atomic(a.out,receipt);raise SystemExit
    assert receipt==read(a.out.with_name("v219-operator-recombine-seal.json"))
    atomic(a.out,dict(scope={k:x["seal"] for k,x in summary.items()},**train(a,ds,factorize=a.arm=="factor")))
