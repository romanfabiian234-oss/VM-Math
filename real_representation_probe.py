"""Scale changes preserve membership but multiplication by a root changes domain."""
from fractions import Fraction as Q
from random import Random
from collections import Counter
import json
import resource
from time import perf_counter
from polynomial_region import Rule,Window,region,check
from rational_sign import OPS,multiply,value,sign




def test():
    totals=Counter()
    start=perf_counter()
    ops=tuple(OPS)
    for seed in range(88500,88740):
        r=Random(seed)
        a,b,c,pole=r.sample(range(-7,8),4)
        win=Window(Q(-9),Q(9),bool(seed%2),True)
        e=multiply((-a,1),(-b,1))
        d=(-pole,1)
        op=ops[seed%len(ops)]
        base=Rule(e,d,op)
        ans=region((base,),win)
        assert check((base,),win,ans)
        spread=Q(r.choice((-9,-3,-1,1,5,17)),r.randrange(1,12))
        alike=Rule(tuple(x*spread for x in e),tuple(y*spread for y in d),op)
        got=region((alike,),win)
        assert check((alike,),win,got)
        assert ans==got
        totals["equivalent_scalings"]+=1
        shape=((-c,1))
        new=Rule(multiply(e,shape),multiply(d,shape),op)
        z=region((new,),win)
        assert check((new,),win,z)
        j=[i for i,b in enumerate(z.roots) if b.lo<c<b.hi]
        assert len(j)==1 and z.roots[j[0]].kind=="pole" and not z.selected_roots[j[0]]
        totals["new_explicit_holes"]+=1
        formerly_allowed=sign(value(e,Q(c)))*sign(value(d,Q(c))) in OPS[op]
        totals["hole_removes_accepted_point"]+=formerly_allowed
    return {"counts":totals,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(test(),indent=2))
