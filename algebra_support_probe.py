"""Exact comparison of linear proofs, with three scratch initializations."""
from collections import Counter
import json
from random import Random
import resource
from time import perf_counter
from algebra_support import build,choose,features,learn,local_proof,score
from linear_goal import solve


def run():
    bank=[build(i,("line","affine")[i%2],1+i%3,9+i%5)
          for i in range(38020,38260)]
    start=perf_counter()
    models={str(d):[learn(bank,i,d) for i in (17,31,73)] for d in (0,3)}
    training=perf_counter()-start
    stats={}
    for shape,n,k,noise in (("line",3,4,18),("affine",6,7,22),
                            ("window",4,5,27),("twisted",7,8,28)):
        out,times=Counter(),Counter()
        for seed in range(82080,82180):
            c=build(seed,shape,n,noise)
            real=solve(c.n,c.rows,c.goal)
            out[real.status]+=1
            p=features(c,0)
            rng=Random(seed)
            options={"random":choose([rng.random() for r in c.rows],k),
                     "target-overlap":choose(p[:,2],k),
                     "planted-control":c.planted}
            for d,ms in models.items():
                for i,w in enumerate(ms):
                    t=perf_counter()
                    options[f"model{d}/{i}"]=choose(score(c,w),k)
                    times[f"model{d}/{i}"]+=perf_counter()-t
            for name,ix in options.items():
                t=perf_counter()
                why,outcome=local_proof(c,ix)
                times[name+"_verify"]+=perf_counter()-t
                out[name+"_"+why]+=1
                if why=="proved":
                    assert real.status=="proved" and outcome==real.answer
                raw,v=local_proof(c,ix,check_global=False)
                if raw=="proved" and real.status=="inconsistent":
                    out[name+"_uncaught_conflict_without_guard"]+=1
        stats[shape]={"counts":out,"times_s":times}
    return {"panels":stats,"training_wall_s":training,"models":models,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
