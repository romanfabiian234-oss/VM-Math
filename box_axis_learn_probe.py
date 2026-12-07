"""Train on two families; evaluate under matched split budgets on old and new families."""
from collections import Counter
from fractions import Fraction as Q
import json
import resource
from time import perf_counter
from box2d import seek,check
from box2d_probe import case
from box_axis_learn import training,fit,model,variation_axis


def run():
    t=perf_counter()
    generated=training()
    label=perf_counter()-t
    t=perf_counter()
    states=[fit(generated,k) for k in (17,27,53)]
    fit_time=perf_counter()-t
    pick=tuple(map(model,states))
    panels={}
    for kind in ("bowl","multi","shift"):
        out,times=Counter(),Counter()
        for s in range(49901,49919):
            p,b,truth=case(s,kind)
            out["cases"]+=1
            for route,helper in (("widest",None),("gain",None),("variable",variation_axis),
                                 *((f"learned{i}",m) for i,m in enumerate(pick))):
                t=perf_counter()
                z=seek(p,b,tol=Q(1,500),budget=35,strategy="agent" if helper else route,agent=helper)
                times[route]+=perf_counter()-t
                assert check(p,b,z,"bernstein",tol=Q(1,500))
                assert z.lo<=truth<=z.hi
                out[route+"_"+z.status]+=1
                out[route+"_gap_micro"]+=float(z.hi-z.lo)*1e6
                out[route+"_steps"]+=z.splits
        panels[kind]={"counts":out,"search_seconds":times}
    return {"panels":panels,"train_examples":len(generated[0]),
            "label_seconds":label,"training_seconds":fit_time,"weights":states,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
