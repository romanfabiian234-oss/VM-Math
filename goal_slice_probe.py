"""Reproduce the original-form query selection experiment."""
from collections import Counter
import json
import random
import resource
import time

from goal_slice import (backward, chosen, closure, essential, features, learn,
                        make, productive, replay, witness)


def main():
    train = [make(i, ["chain", "fork"][i % 2], 1+i % 4, 7+i % 5) for i in range(180)]
    models, train_seconds = {}, {}
    columns = {"blind": (0, 1, 2), "query4": tuple(range(8))}
    for name, cols in columns.items():
        start = time.perf_counter()
        models[name] = [learn(train, seed, cols) for seed in (42, 101, 239)]
        train_seconds[name] = time.perf_counter()-start
    records = {}
    for name, family, depth, decoys in [
        ("new-operands", "chain", 3, 22), ("depth9", "fork", 9, 24),
        ("held-family", "braid", 5, 24), ("joint-stress", "braid", 11, 42),
    ]:
        cases = [make(i, family, depth, decoys) for i in range(9000, 9120)]
        stats, times = {}, Counter()
        for c in cases:
            full = closure(c.facts, c.rules)
            goals = set(c.query) & full
            assert len(goals) == abs(c.sign)
            critical = essential(c)
            for meth in ["random", "lexical", *[f"{k}-{i}" for k in models for i in range(3)],
                         "backward", "supported", "oracle"]:
                start = time.perf_counter()
                x = features(c) if meth.startswith(("blind", "query4")) else None
                cost = 0
                if meth == "lexical":
                    scores = [int(f in c.query) for f in c.facts]
                elif meth == "random":
                    rng = random.Random(616)
                    scores = [rng.random() for f in c.facts]
                elif meth == "backward":
                    ids = backward(c)
                    scores = [int(f in ids) for f in c.facts]
                elif meth == "supported":
                    ids, cost = productive(c)
                    scores = [int(f in ids) for f in c.facts]
                elif meth == "oracle":
                    scores = [int(f in critical) for f in c.facts]
                else:
                    k, i = meth.rsplit("-", 1)
                    scores = x[:, columns[k]] @ models[k][int(i)]
                for budget in (4, 8, 16):
                    evidence = chosen(c, scores, budget)
                    result = {goal for goal in c.query
                              if replay(evidence, c.rules, goal,
                                        witness(evidence, c.rules, goal))}
                    assert not (result - goals)
                    counts = stats.setdefault(f"{meth}@{budget}", Counter())
                    counts.update({
                        "critical_kept": len(critical & set(evidence)),
                        "critical_total": len(critical), "proofs": len(result),
                        "proofs_possible": len(goals), "false_proofs": len(result-goals),
                        "partial_abstentions": int(not result),
                    })
                times[meth] += time.perf_counter()-start
                times[f"{meth}/support_rule_visits"] += cost
        records[name] = {"counts": stats, "wall_s_including_replay": dict(times)}
    print(json.dumps({"train_seconds": train_seconds,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "weights": {k: [w.tolist() for w in ws] for k, ws in models.items()},
                      "splits": records}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
