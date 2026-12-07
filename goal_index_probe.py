"""Frozen external test: full versus scoped exact reasoning on shared theories."""
from collections import Counter
from hashlib import sha256
import json
import resource
import sys
import time
from goal_index import GroundIndex
from goal_lazy import LazyGround
from proofwriter_owa import closure, decide, ground, opposite, parse_query, parse_theory, V
from proofwriter_probe import SELECTED, label


def run(path):
    counts,seconds = Counter(),Counter()
    digest = sha256()
    with open(path,"rb") as f:
        for raw in f:
            digest.update(raw)
            d = json.loads(raw)
            t = time.perf_counter()
            facts,rules = parse_theory(d["theory"],wide=True)
            q = [parse_query(x["question"],wide=True) for x in d["questions"].values()]
            goals = {a for p in q for a in (p,opposite(p))}
            seconds["parse"] += time.perf_counter()-t
            t = time.perf_counter()
            reference = closure(facts,rules,extra=tuple(goals))
            seconds["existing_full"] += time.perf_counter()-t
            t = time.perf_counter()
            names = {a for x in (*facts,*goals) for a in x.args}
            for r in rules:
                names.update(x for a in (*r.body,r.head) for x in a.args if x != V)
            flat = []
            for r in rules:
                for v in names if any(V in a.args for a in (*r.body,r.head)) else ("",):
                    flat.append((tuple(ground(p,v) for p in r.body),ground(r.head,v)))
            index = GroundIndex(facts,flat)
            seconds["new_index"] += time.perf_counter()-t
            t = time.perf_counter()
            got,edges,total = index.answer()
            seconds["new_full"] += time.perf_counter()-t
            assert got == reference
            counts.update(theories=1,questions=len(q),ground_rules=total,full_edges=edges)
            for j,k in ((1,1),(4,4),(16,16),("all",len(q)+1)):
                t = time.perf_counter()
                all_got = set()
                for start in range(0,len(q),k):
                    a = {x for p in q[start:start+k] for x in (p,opposite(p))}
                    found,edges,scoped = index.answer(a)
                    assert found==reference & a
                    counts[f"edges_{j}"] += edges
                    counts[f"selected_rules_{j}"] += scoped
                    all_got.update(found)
                seconds[f"scoped_{j}"] += time.perf_counter()-t
                assert all_got == reference & goals
            t = time.perf_counter()
            lazy = LazyGround(facts,rules,tuple(goals))
            found,edges,scoped = lazy.answer(goals)
            seconds["lazy_all_including_build"] += time.perf_counter()-t
            assert found == reference & goals
            counts.update(lazy_all_edges=edges,lazy_all_rules=scoped)
            t = time.perf_counter()
            lazy = LazyGround(facts,rules,tuple(goals))
            for g in q:
                pair = {g, opposite(g)}
                found,edges,scoped = lazy.answer(pair)
                assert found == reference & pair
                counts.update(lazy_single_edges=edges,lazy_single_rules=scoped)
            seconds["lazy_one_by_one_including_build"] += time.perf_counter()-t
            counts["matches_labels"] += sum(decide(got,g)==label(x["answer"])
                            for g,x in zip(q,d["questions"].values()))
    assert digest.hexdigest()==SELECTED["depth3"]
    return {"counts":dict(counts),"seconds":dict(seconds),"sha256":digest.hexdigest(),
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]),indent=2))
