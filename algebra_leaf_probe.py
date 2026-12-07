"""Baseline exact proof, leaf-lifted proof, and irreducible dense control."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from algebra_support import build,Case
from algebra_leaf import lifted
from linear_goal import solve,verify


def deep(seed):
    rng=Random(seed)
    n=24
    vals=[rng.randrange(-24,24) for i in range(n)]
    rows=[]
    for k in range(26):
        a={i:rng.choice((-2,-1,1,2)) for i in rng.sample(range(n),5)}
        rows.append((a,sum(vals[i]*v for i,v in a.items())))
    if seed%5==0:
        a,b=rows[-1]
        rows.append((a,b+Q(1,3)))
    return Case(n,tuple(rows),{0:1,1:-2},())


def run():
    report={}
    for group in ("line","affine","window","twisted","dense"):
        aux,times=Counter(),Counter()
        for i in range(31320,31360):
            p=deep(i) if group=="dense" else build(i,group,6,32)
            for flavor in ("leaf","full") if i%2 else ("full","leaf"):
                t=perf_counter()
                if flavor=="full":
                    direct=solve(p.n,p.rows,p.goal)
                    assert verify(p.n,p.rows,p.goal,direct)
                else:
                    result,keep,lost=lifted(p.n,p.rows,p.goal)
                times[flavor]+=perf_counter()-t
            assert result.status==direct.status
            if direct.status=="proved":
                assert result.answer==direct.answer
            aux[result.status]+=1
            aux["rows_before"]+=len(p.rows)
            aux["rows_after"]+=keep
        report[group]={"counts":aux,"times_s_including_verify":times}
    return {"panels":report,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
