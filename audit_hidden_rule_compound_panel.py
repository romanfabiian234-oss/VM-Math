"""Offline independence audit for the sealed hidden-rule compound panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from audit_hidden_rule_induction_reference import FiniteVersionSpace, evaluate_rule, grammar, lattice
from vm_hidden_rule_compound_split import ARM_HELD, held_guard


def audit(rows, prior_queries):
    rows = list(rows)
    ref = FiniteVersionSpace(lattice(-3, 3), grammar(), evaluate_rule)
    factors = {g: j for j, g in enumerate(dict.fromkeys(p[:-2] for p in ref.signatures))}
    assert len(factors) == 54 and len(ref.signatures) == 3024
    exact = Counter()
    families = Counter()
    parents = defaultdict(list)
    ids = set()
    for row in rows:
        i = row["id"]
        q = tuple(row["query"])
        d = [(tuple(x), y) for x,y in row["demos"]]
        if (i in ids or q in prior_queries or max(map(abs,q)) != 3
                or len({x for x,_ in d if max(map(abs,x))==3}) < 2):
            raise ValueError("duplicate or non-novel coordinates")
        ids.add(i)
        z = ref.classification(d,q)
        marks = {"unique":"determined","ambiguous":"ambiguous","contradictory":"contradiction"}
        if (z.status != marks[row["status"]] or z.answer != row["answer"]
                or z.compatible_behaviors != row["consistent_behaviors"]):
            raise ValueError("incorrect seal annotations")
        if len(set(x for x,_ in d)) != len(d) or q in {x for x,_ in d}:
            raise ValueError("duplicate observations or shown query")
        exact[z.status] += 1
        families[row["family"]] += 1
        if z.status == "contradiction":
            if any(ref.classification(d[:b]+d[b+1:],q).status=="contradiction" for b in range(len(d))):
                raise ValueError("contradiction is not minimal")
            continue
        syntax = [p for p in ref.signatures if all(evaluate_rule(p,x)==y for x,y in d)]
        if len(syntax) != z.compatible_syntax:
            raise ValueError("raw compatible syntax differs")
        held = []
        for p in syntax:
            forced_guard = held_guard(factors[p[:-2]])
            i0, j0, k0, op, rhs, rel = p[:-2]
            lhs = q[i0]+q[j0] if op=="+" else q[i0]-q[j0]
            constraint = q[k0] if rhs=="third" else 0
            left = lhs<constraint if rel=="lt" else lhs<=constraint if rel=="le" else lhs==constraint
            forced_arm = p[-2 if left else -1] in ARM_HELD
            if not (forced_guard or forced_arm):
                raise ValueError("some compatible syntax uses only seen factors")
            held.append((forced_guard,forced_arm))
        if z.status == "determined":
            g = all(q[0] for q in held)
            a = all(q[1] for q in held)
            category = ("both_required" if g and a else "guard_required" if g else
                        "arm_required" if a else "union_required")
            if (row.get("audit_factor_category") != category
                    or row.get("audit_compatible_syntax_count") != len(syntax)):
                raise ValueError("withheld category metadata differs")
            exact[category] += 1
            parents[row["parent"]].append((tuple(d),q,z.answer,row["family"]))
    for pair in parents.values():
        if len(pair)!=2:
            raise ValueError("missing paired episode")
        (d,q,y,f),(dd,qq,yy,ff)=pair
        if f!=ff or y==yy or {y,yy}&{a for _,a in d+dd}:
            raise ValueError("invalid pair contrast or copied result")
        if f == "query_switch" and not (d==dd and q!=qq):
            raise ValueError("query contrast changed observations")
        if f == "evidence_switch" and not (q==qq and [x for x,_ in d]==[x for x,_ in dd]
                                             and sum(x!=y for x,y in zip(d,dd,strict=True))==1):
            raise ValueError("evidence contrast changed something else")
    return dict(counts=dict(exact),families=dict(families),pairs=len(parents),
                syntax_count=len(ref.signatures),behavior_count=len(ref.behaviors))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True,type=Path)
    p.add_argument("--sha",required=True)
    p.add_argument("--prior",required=True,nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    c=process_time()
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=a.sha:
        raise ValueError("sealed panel hash differs")
    rows=json.loads(raw)["rows"]
    prior={tuple(r["query"]) for f in a.prior for r in json.loads(f.read_text())["rows"]}
    z=dict(results=audit(rows,prior),fixture_sha256=a.sha,cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(z,indent=2,sort_keys=True)+"\n");tmp.replace(a.out)
    print(json.dumps(z))
