"""Compare learned support and numerical sparse-representation candidates."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from sys import argv
from time import perf_counter
from algebra_support import build,Case,choose,local_proof,score
from algebra_sparse_numeric import minimum_norm,pursuit
from linear_goal import solve


def test_case(seed,panel):
    if panel=="ill-conditioned":
        eps=Q(1,1<<(45+seed%17))
        return Case(3,(({0:1,1:1},5),({0:1,1:1+eps},5+eps*2),
                       ({2:1},7)),{0:1},(0,1)),2
    base=build(seed,"twisted" if panel=="twisted" else "window",5,24)
    if panel=="redundant":
        rng=Random(seed)
        rows=list(base.rows)
        for i in base.planted:
            f=rng.choice((-5,-2,2,4))
            r,b=base.rows[i]
            rows.append(({x:f*v for x,v in r.items()},f*b))
        rng.shuffle(rows)
        base=Case(base.n,tuple(rows),base.goal,())
    return base,6


def run(raw):
    models=json.load(open(raw))["models"]["3"]
    out={}
    for panel in ("twisted","window","redundant","ill-conditioned"):
        c,times=Counter(),Counter()
        for seed in range(41080,41160):
            case,k=test_case(seed,panel)
            truth=solve(case.n,case.rows,case.goal)
            for key,fun in (("neural",lambda:choose(score(case,models[0]),k)),
                ("l2",lambda:minimum_norm(case,k)),("reweighted",lambda:minimum_norm(case,k,6)),
                ("pursuit",lambda:pursuit(case,k))):
                t=perf_counter()
                rows=fun()
                times[key+"_propose"]+=perf_counter()-t
                y,v=local_proof(case,rows)
                if y=="proved":
                    assert truth.status=="proved" and v==truth.answer
                c[key+"_"+y]+=1
        out[panel]={"counts":c,"times_s":times}
    return {"panels":out,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(argv[1]),indent=2))
