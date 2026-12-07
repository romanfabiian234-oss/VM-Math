"""Compare factoring once and replaying proofs with repeated fresh factorization."""
from collections import Counter
from random import Random
import json
import resource
from time import perf_counter
from algebra_adjoint import adjoint,prepare_adjoint
from algebra_pivot_probe import generate
from linear_goal import Prepared,verify_batch


def run():
    report={}
    for family,n,q_count,reps in (("sparse",10,1,20),("band",18,8,10),
               ("dense",24,18,6),("dense",46,24,4)):
        expected=Counter()
        times=Counter()
        for j in range(92220,92220+reps):
            r=Random(j+6*n)
            size,data,base=generate(j,family,n)
            goals=[{p:r.choice((-3,-2,1,2)) for p in r.sample(range(size),1+k%4)}
                   for k in range(q_count)]
            methods=("cold","warm","original-memo")
            if j%2:
                methods=tuple(reversed(methods))
            results={}
            for method in methods:
                t=perf_counter()
                if method=="cold":
                    out=tuple(adjoint(size,data,q).claim for q in goals)
                elif method=="warm":
                    out=prepare_adjoint(size,data).many(goals)
                else:
                    player=Prepared(size,data)
                    out=tuple(player.answer(q) for q in goals)
                    if not all(verify_batch(size,data,list(zip(goals,out)))):
                        raise ArithmeticError("baseline failed")
                times[method]+=perf_counter()-t
                results[method]=tuple((p.status,p.answer if p.status=="proved" else None)
                                      for p in out)
            assert len(set(results.values()))==1
            for status,_ in results["warm"]:
                expected[status]+=1
        report[f"{family}/{n}/{q_count}"]={"counts":expected,"seconds":times}
    return {"panels":report,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
