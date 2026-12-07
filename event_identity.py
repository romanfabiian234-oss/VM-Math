"""Recognize explicit shared event identifiers. Mere equal quantities never merge."""
from dataclasses import dataclass
import re
from event_presence import Flagged,possible
from narrative_ambiguity import Step
from narrative_ground import clean,decode,query,split_clauses

REPORT=r"event (?P<key>[a-z][0-9]{1,4}) was (?P<state>confirmed|denied|unresolved) : (?P<body>.+)"


@dataclass(frozen=True)
class IdentityOutcome:
    status:str
    values:tuple=()
    repeated:int=0


def unique_events(text,question,*,duplicate="merge"):
    t=query(question)
    if len(text)>7000 or not t or duplicate not in ("merge","count-twice"):
        return IdentityOutcome("unsupported")
    who,(dim,scale)=t
    known={}
    prefix=[]
    order=[]
    started=False
    for line in split_clauses(text):
        s=clean(line)
        m=re.fullmatch(REPORT,s)
        if not m:
            e=decode(s)
            if not e or e.role!="anchor" or started:
                return IdentityOutcome("unsupported")
            prefix.append(e)
            continue
        started=True
        raw=decode(m["body"])
        if raw is None or raw.role not in ("transfer","add","sub") or raw.dimension!=dim:
            return IdentityOutcome("unsupported")
        flag={"confirmed":"confirmed","denied":"denied","unresolved":"uncertain"}[m["state"]]
        step=Step(raw.role,raw.actor,raw.amount,raw.dimension,raw.recipient)
        if dim=="count" and step.value.denominator!=1:
            return IdentityOutcome("unsupported")
        key=m["key"] if duplicate=="merge" else (len(order),m["key"])
        order.append(key)
        if key in known:
            old=known[key]
            if old.step!=step:
                return IdentityOutcome("unsupported")
            if {old.mode,flag}=={"confirmed","denied"}:
                return IdentityOutcome("inconsistent")
            if old.mode!="uncertain":
                flag=old.mode
        known[key]=Flagged(step,flag)
    if not prefix:
        return IdentityOutcome("unsupported")
    if any(e.dimension!=dim or dim=="count" and e.amount.denominator!=1 for e in prefix):
        return IdentityOutcome("unsupported")
    staged=tuple(Flagged(Step(e.role,e.actor,e.amount,e.dimension)) for e in prefix)+tuple(known.values())
    v=possible(staged,who,scale)
    return IdentityOutcome(v.status,v.values,len(order)-len(known))
