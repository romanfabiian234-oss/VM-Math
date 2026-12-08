"""Private query / affected actor and issue supervision for scope contrasts.

An issue exists in the shared story of both sibling rows. It only makes
the answer unknown when the question asks about the affected actor.
"""
from collections import Counter
import re

import vm_neural_transfer_scope_data as base

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]", re.UNICODE)
ISSUES = ("missing_opening", "missing_amount", "missing_direction", "conflicting_count")
ISSUE_BY_FAMILY = {
    "missing_opening": 0, "missing_amount": 1, "missing_direction": 2,
    "conflicting_copy": 3, "scoped_distractor": 1,
}


def _exact_issue(opening, direction, amount, direction2, amount2):
    assert direction2 in (-1,1) and type(amount2) is int
    flags=(opening is None, amount is None, direction is None, isinstance(opening,tuple))
    assert sum(flags)==1
    return flags.index(True)


def _attach(rows):
    parents={}
    for row in rows:
        parents.setdefault(row["parent"],[]).append(row)
    result=[]
    for members in parents.values():
        assert len(members)==2
        assert Counter(row["status"] for row in members)=={"unique":1,"unknown":1}
        unknown=next(r for r in members if r["status"]=="unknown")
        affected=unknown["ledger"]["queried_actor"]
        al=unknown["ledger"]
        source=al["entries"][al["actors"].index(affected)]
        issue=_exact_issue(*source)
        assert len(base._options(source))>1
        assert issue==ISSUE_BY_FAMILY[unknown["family"]]
        facts=[]
        for row in members:
            led=row["ledger"]
            q=led["queried_actor"]
            assert al["actors"]==led["actors"] and al["entries"]==led["entries"]
            body,sep,request=row["text"].rpartition(". ")
            assert sep and request.endswith("?") and q.lower() in TOKEN.findall(request.lower().replace("'s ", " "))
            narrative=TOKEN.findall((body+".").lower())
            whole=TOKEN.findall(row["text"].lower())
            assert all(t==whole[i] for i,t in enumerate(narrative))
            def indices(name):
                low=name.lower()
                return [i for i,t in enumerate(narrative) if t in (low,low+"'s",low+"’s")]
            qt,at=indices(q),indices(affected)
            assert qt and at and ((qt==at)==(row["status"]=="unknown"))
            assert not (set(qt)&set(at)) or qt==at
            result.append(dict(row,explanation={"question":qt,"affected":at,"issue_index":issue}))
            facts.append(body)
        assert facts[0]==facts[1]
    assert [r["id"] for r in result]==[r["id"] for r in rows]
    return result


def training_rows(seed,parents=256):
    return _attach(base.training_rows(seed,parents))


def development_rows(seed,parents=32):
    return _attach(base.development_rows(seed,parents))
