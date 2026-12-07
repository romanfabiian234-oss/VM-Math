"""Bounded certificate caching, including adversarially broken answers."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
import json
import random
import resource
from time import perf_counter
from linear_goal import Prepared, verify, verify_batch


def audit():
    reports={}
    for n,k in ((16,1),(32,8),(96,48),(192,96)):
        stats=Counter()
        times=Counter()
        for seed in range(1300,1308):
            rng=random.Random(seed)
            rows=[({i:1,i+1:1},7) for i in range(0,n,2)]
            rows.extend(({i:1},2) for i in range(0,n,4))
            p=Prepared(n,rows)
            qs=[{x:1} if i%3 else {x:1,x^1:1}
                for i,x in enumerate(rng.choices(range(n),k=k))]
            claims=[]
            for i,q in enumerate(qs):
                real=p.answer(q)
                if (i+seed)%11==0:
                    if real.status=="proved":
                        real=replace(real,answer=real.answer+Q(1))
                    else:
                        real=replace(real,samples=(real.samples[0],real.samples[0]))
                claims.append((q,real))
            reference=lambda:tuple(verify(n,rows,q,c) for q,c in claims)
            batch=lambda:verify_batch(n,rows,claims)
            methods=(("independent",reference),("batch",batch))
            out={}
            for tag,fun in methods if seed%2 else reversed(methods):
                t=perf_counter()
                out[tag]=fun()
                times[tag]+=perf_counter()-t
            gold=tuple((i+seed)%11!=0 for i in range(k))
            assert out["batch"]==out["independent"]==gold
            stats.update(checks=len(claims),rejected=out["batch"].count(False))
        reports[f"{n}/{k}"]={"seconds":times,"stats":stats}
    return {"reports":reports,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
