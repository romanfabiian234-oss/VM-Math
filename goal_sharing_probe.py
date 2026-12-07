"""Compare sound truncated premise-set search and overlap counterexamples."""
import json
import resource
import time
from collections import Counter
from goal_slice import fact_antichains, essential, replay, sharing_case, witness


def main():
    stats = {}
    for branches in (2, 3, 4):
        for width in (1, 2, 4, 8):
            result = Counter()
            start = time.perf_counter()
            for s in range(9600, 9720):
                c = sharing_case(s, branches, 18)
                evidence, visits = fact_antichains(c, 3, width)
                es = evidence.get(c.query[0], ())
                proof = witness(es, c.rules, c.query[0])
                result["verified"] += replay(es, c.rules, c.query[0], proof)
                result["invalid"] += bool(es) and not replay(es, c.rules, c.query[0], proof)
                result["wrong_sign_proposals"] += c.query[1] in evidence
                result["proof_candidate_visits"] += visits
                result["deletion_oracle_empty"] += not essential(c)
            stats[f"{branches}x{width}"] = {**result, "wall_s": time.perf_counter()-start}
    print(json.dumps({"scores": stats, "peak_rss_kib":
                     resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, indent=2))


if __name__ == "__main__":
    main()
