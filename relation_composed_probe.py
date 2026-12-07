"""Counterfactual surface relations, same names, value, units, different semantics."""
import json
import resource
from collections import Counter
from sys import argv
from time import perf_counter
from relation_binder import composed,generated_composed,grammar,pick,literal,contact


def run(path):
    with open(path) as f:
        models=json.load(f)["checkpoint"]
    t=perf_counter()
    scores={}
    for form in ("tail","prefix","reference","unconfirmed","not"):
        results=Counter()
        for i in range(72100,72180):
            unit="g" if i%3==0 else "kg"
            for word in ("more","less","heavier","lighter"):
                e=generated_composed(i,form,word,unit)
                choices={"strict_composed":composed(e.sentence),
                         "fixed_grammar":grammar(e.sentence),
                         "literal":literal(e.sentence),
                         **{f"learned{i}":pick(e.sentence,m) for i,m in enumerate(models)}}
                for strategy,sign in choices.items():
                    got=contact(e,sign)
                    results[strategy+"_right"]+=got==e.expected
                    results[strategy+"_false_number"]+=got is not None and got!=e.expected
                    results[strategy+"_refusals"]+=got is None
        scores[form]=results
    return {"scores":scores,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(argv[1]),indent=2))
