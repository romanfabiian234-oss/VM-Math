"""Analytic optima, disjoint constraints and unseen tiny feasible islands."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from box2d_probe import sq,plus
from constrained_box import seek,check


def run():
    counts=Counter()
    started=perf_counter()
    for seed in range(94600,94660):
        rng=Random(seed)
        c=Q(rng.randrange(1,14),10)
        square={(2,0):1,(0,2):1}
        b=((0,2),(0,2))
        bound=({(1,0):1,(0,1):1,(0,0):-c},)
        z=seek(square,b,bound,budget=100,seeds=((c/2,c/2),),tol=Q(1,500))
        assert check(square,b,bound,z,tol=Q(1,500))
        assert z.lower<=c*c/2==z.upper
        counts["known_linear_constraint"]+=1
        counts["linear_"+z.status]+=1
        bad=({(1,0):1,(0,0):Q(-3,2)},{(1,0):-1,(0,0):Q(1,3)})
        v=seek(square,b,bad,budget=100)
        assert v.status=="infeasible" and check(square,b,bad,v)
        counts["certain_infeasible"]+=1
        a,b0=Q(rng.randrange(1,40),41),Q(rng.randrange(1,42),43)
        obj=plus(sq({(1,0):1,(0,0):-a}),sq({(0,1):1,(0,0):-b0}))
        island={k:-v for k,v in obj.items()}
        island[(0,0)]+=Q(1,2**38)
        v=seek(obj,b,(island,),budget=12)
        assert v.status=="feasibility_unknown" and check(obj,b,(island,),v)
        assert check(obj,b,(island,),seek(obj,b,(island,),budget=12,seeds=((a,b0),)))
        counts["tiny_feasible_not_visible_at_budget"]+=1
    return {"counts":counts,"wall_s":perf_counter()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
