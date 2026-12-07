"""Compare stored forward provenance and required-only reverse certificates."""
from collections import Counter
import json
import resource
from time import perf_counter
from algebra_adjoint import adjoint
from algebra_integer import integer_solve
from algebra_pivot import solve_pivot
from algebra_pivot_probe import generate


def run():
    data={}
    for what,n,t in (("sparse",26,24),("band",38,20),("dense",28,24),("dense",48,8)):
        c,elapsed=Counter(),Counter()
        for seed in range(29911,29911+t):
            problem=generate(seed,what,n)
            orders=[("forward",integer_solve),("reverse",adjoint),
                    ("rational",lambda *p:solve_pivot(*p,mode="markowitz"))]
            if seed%2:
                orders.reverse()
            ran={}
            for k,method in orders:
                t0=perf_counter()
                r=method(*problem)
                elapsed[k]+=perf_counter()-t0
                ran[k]=r.claim
                if k=="reverse":
                    c["reverse_terms"]+=r.divs
                    c["reverse_factors"]+=r.saved_factors
                    c["reverse_peak_bits"]=max(c["reverse_peak_bits"],r.peak_bits)
                elif k=="forward":
                    c["forward_terms"]+=r.exact_divisions
                    c["forward_peak_bits"]=max(c["forward_peak_bits"],r.peak_bits)
            assert len({p.status for p in ran.values()})==1
            if ran["reverse"].status=="proved":
                assert len({p.answer for p in ran.values()})==1
            c[ran["reverse"].status]+=1
        data[f"{what}/{n}"]={"counts":c,"times_s_including_replay":elapsed}
    return {"panels":data,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
