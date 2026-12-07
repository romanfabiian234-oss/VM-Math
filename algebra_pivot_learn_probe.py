"""New seed ranges and a held dense topology for proof preserving pivots."""
from collections import Counter
import json
import resource
from time import perf_counter
from algebra_pivot import solve_pivot
from algebra_pivot_learn import data,fit,rank
from algebra_pivot_probe import generate
from linear_goal import solve


def main():
    td=perf_counter()
    ds=data()
    data_s=perf_counter()-td
    t=perf_counter()
    weights=[fit(ds,j) for j in (7,17,29)]
    training=perf_counter()-t
    models=[rank(w) for w in weights]
    report={}
    for shape,n in (("sparse",20),("band",26),("dense",18)):
        c,elapsed=Counter(),Counter()
        for i in range(82551,82581):
            p=generate(i,shape,n)
            known=solve(*p)
            order=[("markowitz",None),("structure",None),("lookahead",None),
                   *((f"learned{k}",m) for k,m in enumerate(models))]
            if i%2:
                order.reverse()
            for mode,m in order:
                t=perf_counter()
                ans=solve_pivot(*p,mode="learned" if m else mode,model=m)
                elapsed[mode]+=perf_counter()-t
                assert ans.claim.status==known.status
                if known.status=="proved":
                    assert ans.claim.answer==known.answer
                c[mode+"_operations"]+=ans.update_terms
                c[mode+"_fill"]+=ans.projected_fill
                c[mode+"_bits"]+=ans.coefficient_bits
                c[mode+"_peak"]=max(c[mode+"_peak"],ans.peak_nonzero)
        report[shape]={"counts":c,"s":elapsed}
    return {"panels":report,"label_seconds":data_s,"training_seconds":training,
            "train_rows":len(ds[0]),"weights":weights,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
