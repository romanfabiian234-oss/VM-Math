"""Blind generated acquisition families and independent exact rank control."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from random import Random
import json
import resource
from time import perf_counter
import sympy as sp
from linear_measure import Measurement,certify_value,choose


def oracle(n,known,target,pool):
    v=lambda r:[r.get(i,0) for i in range(n)]
    rows=[v(r) for r in known]
    goal=v(target)
    best=None
    for k in range(len(pool)+1):
        for ix in combinations(range(len(pool)),k):
            fee=sum(pool[i].cost for i in ix)
            if best is not None and fee>=best:
                continue
            m=[*rows,*(v(pool[i].row) for i in ix)]
            rank=lambda a: sp.Matrix(a).rank() if a else 0
            if rank(m)==rank([*m,goal]):
                best=fee
    return best


def case(seed,pattern):
    r=Random(seed)
    ns=r.sample(range(7),7)
    x,y,z,w,u,v,k=ns
    signs=[r.choice((-3,-2,-1,1,2,3)) for _ in range(7)]
    known=[{u:2,v:1}]
    if pattern=="difference":
        target={x:1}
        pool=[Measurement({x:1,y:1},2),Measurement({y:1},2),
              Measurement({x:1},8),Measurement({w:1},1),Measurement({z:1},1)]
    elif pattern=="chain":
        target={x:1}
        pool=[Measurement({w:1},1),Measurement({y:1,z:1},1),
              Measurement({z:1},2),Measurement({x:1,y:1},2),
              Measurement({u:1},1),Measurement({x:1},12)]
    elif pattern=="known-quotient":
        target={u:1,v:1}
        pool=[Measurement({u:1},3),Measurement({x:1},1),
              Measurement({v:1},8),Measurement({w:1,z:2},1)]
    elif pattern=="unavailable":
        target={k:1}
        pool=[Measurement({x:1},1),Measurement({y:1},1),
              Measurement({u:1,z:1},1),Measurement({w:1},1)]
    else:
        target={x:1,u:1}
        pool=[Measurement({x:1,y:1},7),Measurement({u:1,y:-1},2),
              Measurement({x:1},6),Measurement({u:1,z:1},4),
              Measurement({z:1},3),Measurement({u:1,x:1},13)]
    r.shuffle(pool)
    return known,target,pool,signs


def run():
    outputs={}
    tv,computed=0.,0.
    for fam in ("difference","chain","known-quotient","unavailable","mixed"):
        out=Counter()
        for s in range(41090,41130):
            known,target,pool,actual=case(s,fam)
            t=perf_counter()
            k=oracle(7,known,target,pool)
            tv+=perf_counter()-t
            known_rows=[(r,sum(v*actual[i] for i,v in r.items())) for r in known]
            for name in ("exact","direct","rank","greedy"):
                t=perf_counter()
                got=choose(7,known,target,pool,strategy=name)
                computed+=perf_counter()-t
                out[name+"_optimal"]+=got.cost==k
                out[name+"_identified"]+=got.cost is not None
                out[name+"_cost"]+=got.cost or 0
                out[name+"_visits"]+=got.visits
                if name=="exact":
                    assert got.cost==k
                if got.cost is not None:
                    vals=[sum(v*actual[i] for i,v in pool[j].row.items()) for j in got.indices]
                    proof=certify_value(7,known_rows,target,pool,got.indices,vals)
                    assert proof.status=="proved" and proof.answer==Q(
                        sum(v*actual[i] for i,v in target.items()))
        outputs[fam]=out
    return {"metrics":outputs,"oracle_wall_s":tv,"solver_wall_s":computed,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
