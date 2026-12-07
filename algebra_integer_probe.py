"""Verify exact integer pivots separately from their arithmetic cost."""
from collections import Counter
import json
import resource
from time import perf_counter
from algebra_integer import integer_solve
from algebra_pivot import solve_pivot
from algebra_pivot_probe import generate


def run():
    panels={}
    for name,n in (("sparse",24),("band",26),("dense",24)):
        c,tm=Counter(),Counter()
        for seed in range(99640,99672):
            matrices=generate(seed,name,n)
            ran={}
            for what in ("int","rational") if seed%2 else ("rational","int"):
                t=perf_counter()
                if what=="int":
                    result=integer_solve(*matrices)
                    c["integer_divisions"]+=result.exact_divisions
                    c["integer_max_bits"]=max(c["integer_max_bits"],result.peak_bits)
                else:
                    result=solve_pivot(*matrices,mode="markowitz")
                    c["rational_updates"]+=result.update_terms
                    c["rational_max_bits"]=max(c["rational_max_bits"],result.coefficient_bits)
                tm[what]+=perf_counter()-t
                ran[what]=result.claim
            a,b=ran["int"],ran["rational"]
            assert a.status==b.status
            if a.status=="proved":
                assert a.answer==b.answer
            c[a.status]+=1
        panels[name]={"counts":c,"times_s":tm}
    return {"panels":panels,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
