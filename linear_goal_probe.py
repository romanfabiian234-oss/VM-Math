"""Exact rank and rational feasibility check against independent SymPy."""
from collections import Counter
from fractions import Fraction as Q
import json
import random
import resource
from time import perf_counter
import sympy as sp
from linear_goal import solve,verify


def run():
    metrics=Counter()
    timers=Counter()
    for seed in range(19001,19301):
        rng=random.Random(seed)
        n=8
        true=[Q(rng.randrange(-8,9),rng.randrange(1,5)) for _ in range(n)]
        coeffs=[{i:rng.choice([-3,-2,-1,1,2,3])
                 for i in rng.sample(range(n),rng.randint(1,4))}
                for _ in range(1+seed%10)]
        rows=[(a,sum(v*true[i] for i,v in a.items())) for a in coeffs]
        if seed%5==0:
            a,b=rng.choice(rows)
            rows.append((a,b+1))
        q=dict(rng.choice(coeffs)) if seed%2 else {i:1 for i in rng.sample(range(n),3)}
        rng.shuffle(rows)
        t=perf_counter()
        a=sp.Matrix([[coeff.get(i,0) for i in range(n)] for coeff,_ in rows])
        b=sp.Matrix([val for _,val in rows])
        ass=sp.linsolve((a,b))
        if ass is sp.EmptySet:
            state,value="inconsistent",None
        else:
            sample=next(iter(ass))
            expr=sum((c*sample[i] for i,c in q.items()),sp.S.Zero)
            state,value=(("underdetermined",None) if expr.free_symbols else ("proved",Q(expr)))
        timers["sympy"]+=perf_counter()-t
        for tag in ("split","full"):
            t=perf_counter()
            result=solve(n,rows,q,split=(tag=="split"))
            timers[tag]+=perf_counter()-t
            assert verify(n,rows,q,result)
            assert result.status==state and (state!="proved" or result.answer==value)
            metrics[tag+"_"+state]+=1
    scale={}
    for blocks in (4,16,52):
        rows=[]
        for i in range(blocks):
            off=i*4
            rows.extend([({off:2,off+1:1},7),({off+1:1,off+2:1},4),
                          ({off+2:1,off+3:3},Q(35,2)),({off:1,off+3:1},8)])
        rng=random.Random(177)
        rng.shuffle(rows)
        query={0:1}
        samples=Counter()
        for i in range(7):
            for split in (True,False) if i%2==0 else (False,True):
                t=perf_counter()
                n=blocks*4
                result=solve(n,rows,query,split=split)
                assert verify(n,rows,query,result)
                samples["split" if split else "full"]+=perf_counter()-t
                assert result.answer==Q(7,2)
        scale[blocks]={"seconds":samples,"rows":len(rows)}
    return {"counts":metrics,"seconds":timers,"scale":scale,"peak_rss_kib":
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
