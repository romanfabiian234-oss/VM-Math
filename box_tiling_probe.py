"""Separate genuine nonconvex controls from uncertified convexity."""
from collections import Counter
from fractions import Fraction as Q
import json
import resource
from time import perf_counter
from box_convex import fast_min,verify_support
from box_convex_probe import sample
from box2d import seek,check


def run():
    out={}
    for family in ("bowl","quartic","saddle","almost-flat"):
        counts,tm=Counter(),Counter()
        for seed in range(71820,71844):
            p,rect,truth=sample(seed,"quartic" if family=="almost-flat" else family)
            if family=="almost-flat":
                # Scaling preserves a true convex quartic but puts it below mu=1.
                p={k:Q(v,20) for k,v in p.items()}
                truth=Q(truth,20)
            for mode in ("one-box","tiled","general"):
                t=perf_counter()
                if mode=="general":
                    a=seek(p,rect,budget=35)
                    assert check(p,rect,a,"bernstein") and a.lo<=truth<=a.hi
                else:
                    a=fast_min(p,rect,deep=mode=="tiled")
                    if a.status!="not_certified":
                        assert verify_support(p,rect,a) and a.lo<=truth<=a.hi
                        counts[mode+"_leaves"]+=len(a.tiles)
                tm[mode]+=perf_counter()-t
                counts[mode+"_"+a.status]+=1
        out[family]={"counts":counts,"times_s_including_verify":tm}
    return {"panels":out,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
