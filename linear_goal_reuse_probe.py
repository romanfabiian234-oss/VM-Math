"""Same exact certificates, compare recomputing elimination and reusing it."""
from collections import Counter
from fractions import Fraction as Q
import random
import json
import resource
from time import perf_counter
from linear_goal import Prepared, solve, verify


def run():
    table={}
    for blocks,wants in ((8,1),(8,8),(24,24),(48,48)):
        times=Counter()
        counts=Counter()
        for seed in range(22,28):
            rng=random.Random(seed+blocks)
            rows=[]
            for j in range(blocks):
                x,y,z,w=range(j*4,j*4+4)
                rows.extend([({x:1,y:1},7),({y:1,z:1},4),({z:1,w:1},6)])
                if j%3:
                    rows.append(({w:1},2))
            rng.shuffle(rows)
            query=[]
            for j in range(wants):
                x=(j%blocks)*4
                query.append({x:Q(1),x+1:Q(1)} if j%4==0 else {x:Q(1)})
            for mode in (("warm","cold") if seed%2==0 else ("cold","warm")):
                t=perf_counter()
                p=Prepared(blocks*4,rows) if mode=="warm" else None
                got=[p.answer(q) if p else solve(blocks*4,rows,q) for q in query]
                times[mode+"_answer"]+=perf_counter()-t
                assert all(g==solve(blocks*4,rows,q) for q,g in zip(query,got))
                t=perf_counter()
                assert all(verify(blocks*4,rows,q,g) for q,g in zip(query,got))
                times[mode+"_verify"]+=perf_counter()-t
                if mode=="warm":
                    for g in got:
                        counts[g.status]+=1
        table[f"{blocks}/{wants}"]={"seconds":times,"counts":counts}
    return {"rows":table,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
