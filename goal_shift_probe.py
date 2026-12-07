"""Frozen rankers on changed distractor distribution; exact closure ablation."""
import json
import resource
import time
from collections import Counter
import numpy as np
from goal_slice import (camouflage, chosen, closure, features, focused_closure,
                        make, productive, replay, witness)


def main(original_json):
    old = json.load(open(original_json, encoding="utf-8"))
    rows = {}
    for family,depth in (("chain",3),("fork",9),("braid",11)):
        c = Counter()
        seconds = Counter()
        for seed in range(14000,14120):
            raw = make(seed, family, depth, 35)
            case = camouflage(raw, seed+330, 5)
            trivial = set(case.query) & closure(raw.facts,raw.rules)
            t = time.perf_counter()
            true = set(case.query) & closure(case.facts,case.rules)
            seconds["full"] += time.perf_counter()-t
            assert true == trivial
            t = time.perf_counter()
            got, work, rules = focused_closure(case)
            seconds["focused"] += time.perf_counter()-t
            assert got == true
            c["rule_count"] += len(case.rules)
            c["scoped_rules"] += rules
            c["scope_cost"] += work
            c["proofs_possible"] += len(got)
            c["exact_match"] += int(got == true)
            x = features(case)
            p,_ = productive(case)
            for name,scores in [("supported",[f in p for f in case.facts])]+[
                    (f"{model}-{i}",x[:, :n]@np.asarray(w))
                    for model,n in [("blind",3),("query4",8)]
                    for i,w in enumerate(old["weights"][model])]:
                fs = chosen(case, scores, 8)
                hits = {g for g in case.query
                        if replay(fs,case.rules,g,witness(fs,case.rules,g))}
                assert not(hits-true)
                c[name] += len(hits)
        rows[family] = {**c, "wall_seconds": dict(seconds)}
    print(json.dumps({"rows":rows,"peak_rss_kib":
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
