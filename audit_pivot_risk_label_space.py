"""Cheap verified diagnostics of where one counterfactual pivot can matter."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def analyze(paths):
    data=[json.loads(p.read_bytes()) for p in paths]
    seals={d["config"]["train_seal"] for d in data}
    if len(seals)!=1:raise ValueError("mixing training provenance")
    # Schema-defined positions in the frozen risk model. This file inspects
    # evidence only, so it intentionally avoids loading the numerical stack.
    num,den,unit=0,1,4
    front=Counter();classes=defaultdict(Counter);labels=defaultdict(Counter);fingerprints=defaultdict(Counter)
    ids=set()
    for d in data:
        for j in d["records"]:
            f=j["family"];classes[f]["sources"]+=1;good=False;bad=False
            if j["id"] in ids:raise ValueError("reused training source")
            ids.add(j["id"])
            for q in j["frontiers"]:
                z=q["branches"]
                front["frontiers"]+=1;front["verified_branches"]+=len(z)
                front["excluded_branches"]+=len(q["excluded"])
                front["baseline_choices_disagreed"]+=int(q["unit"]!=q["height"])
                co={r["completed"] for r in z}
                front["frontiers_both_outcomes"]+=int(co=={0,1})
                front["frontiers_all_fail"]+=int(co=={0})
                front["frontiers_all_solve"]+=int(co=={1})
                u=next((r for r in z if r["row"]==q["unit"]),None)
                if u and not u["completed"] and 1 in co:good=True
                if u and u["completed"] and 0 in co:bad=True
                for a,b in combinations(z,2):
                    if a["completed"]==b["completed"]:continue
                    win,lose=(a,b) if a["completed"] else (b,a)
                    x,y=win["features"],lose["features"]
                    hx=round((x[num]+x[den])*30);hy=round((y[num]+y[den])*30)
                    labels[f]["completion_pairs"]+=1
                    labels[f]["completion_pairs_larger_coefficient_preferred"]+=int(hx>hy)
                    labels[f]["completion_pairs_equal_height"]+=int(hx==hy)
                    labels[f]["completion_pairs_nonunit_over_unit"]+=int(not x[unit] and y[unit])
                    tup=tuple(round(t,6) for t in (*x,*y));rev=tuple(round(t,6) for t in (*y,*x))
                    k=min(tup,rev);fingerprints[k]["lex_wins" if k==tup else "reverse_wins"]+=1
            classes[f]["unit_failed_source_with_an_observed_rescue"]+=int(good)
            classes[f]["unit_solved_source_with_an_observed_regression"]+=int(bad)
    return dict(sources=len(ids),train_seal=next(iter(seals)),frontiers=front,by_family=classes,completion_pairs=labels,
                exact_feature_pair_conflicts=sum(len(v)>1 for v in fingerprints.values()),
                distinct_oriented_feature_pairs=len(fingerprints),shards={p.name+":"+p.parent.name:sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards",type=Path,nargs="+");p.add_argument("--out",type=Path);a=p.parse_args()
    z=analyze(a.shards);txt=json.dumps(z,indent=2)+"\n"
    if a.out:
        tmp=a.out.with_suffix(".tmp");tmp.write_text(txt);tmp.replace(a.out)
    else:print(txt,end="")
