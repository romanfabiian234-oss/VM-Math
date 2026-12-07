"""Matched outcome metrics under rescaling, renumbering and row permutations."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import numpy as np
import resource
from sys import argv
from time import perf_counter
from algebra_support import Case,build,learn,score,choose,local_proof


def transform(case,seed):
    r=Random(seed)
    variables=list(range(case.n))
    r.shuffle(variables)
    slots=list(range(len(case.rows)))
    r.shuffle(slots)
    reshaped=[]
    for j in slots:
        a,b=case.rows[j]
        c=r.choice((-1,1))*Q(r.randrange(1,25),r.randrange(1,8))
        reshaped.append(({variables[i]:c*v for i,v in a.items()},c*b))
    return Case(case.n,tuple(reshaped),{variables[i]:v for i,v in case.goal.items()},()),slots


def run(old_data):
    old=json.load(open(old_data))["models"]["3"]
    train=[build(i,("line","affine")[i%2],1+i%3,9+i%5) for i in range(38020,38260)]
    t=perf_counter()
    stable=[learn(train,j,3,invariant=True) for j in (17,31,73)]
    fit=perf_counter()-t
    stats={}
    for kind in ("line","window","twisted"):
        c=Counter()
        for seed in range(90300,90400):
            original=build(seed,kind,5,23)
            k=6
            transformed,back=transform(original,seed+100)
            for typ,all_models in (("before",old),("invariant",stable)):
                for i,w in enumerate(all_models):
                    f,g=score(original,w),score(transformed,w)
                    if typ=="invariant":
                        assert np.allclose(f[back],g,atol=1e-12,rtol=1e-12)
                    tag=f"{typ}/{i}"
                    c[tag+"_changed_logits"]+=not np.allclose(f[back],g,atol=1e-12,rtol=1e-12)
                    a,_=local_proof(original,choose(f,k))
                    b,_=local_proof(transformed,choose(g,k))
                    c[tag+"_original_proved"]+=a=="proved"
                    c[tag+"_transformed_proved"]+=b=="proved"
                    c[tag+"_outcome_changed"]+=a!=b
        stats[kind]=c
    return {"panels":stats,"training_s":fit,"models":stable,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(argv[1]),indent=2))
