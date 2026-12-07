"""Two clocks: when an event happened and when an observation becomes available."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from narrative_ground import NAME,UNIT,UNITS,clean,decode,split_clauses
from narrative_joint_ledger import execute,check_arithmetic

TAG=r"[a-z][0-9]{1,4}"
REC=rf"recorded day (?P<seen>[0-9]{{1,3}}) , entry (?P<tag>{TAG}) reports day (?P<day>[0-9]{{1,3}}) : (?P<body>.+)"
VOID=rf"recorded day (?P<seen>[0-9]{{1,3}}) , entry (?P<tag>{TAG}) was voided"
ASK=rf"how much did (?P<who>{NAME}) have in (?P<unit>{UNIT}) by event day (?P<dt>[0-9]{{1,3}}) using records through day (?P<seen>[0-9]{{1,3}}) \?"


@dataclass(frozen=True)
class Snapshot:
    status:str
    amount:Q|None=None
    active_entries:tuple=()
    applied_voids:tuple=()


def snapshot(text,question):
    q=re.fullmatch(ASK,clean(question))
    if not q or len(text)>7000:
        return Snapshot("unsupported")
    event_cut,known_cut=int(q["dt"]),int(q["seen"])
    if event_cut>known_cut:
        return Snapshot("unsupported")
    started={}
    erased={}
    for line in split_clauses(text):
        p=clean(line)
        m=re.fullmatch(REC,p)
        v=None if m else re.fullmatch(VOID,p)
        if not m and not v:
            return Snapshot("unsupported")
        s=int((m or v)["seen"])
        if s>known_cut:
            continue
        tag=(m or v)["tag"]
        if m:
            day=int(m["day"])
            if s<day or tag in started:
                return Snapshot("unsupported")
            started[tag]=(s,day,m["body"])
        else:
            if tag in erased:
                return Snapshot("unsupported")
            erased[tag]=s
    for k,d in erased.items():
        if k not in started or started[k][0]>=d:
            return Snapshot("unsupported")
    ids=[(day,k,body) for k,(s,day,body) in started.items()
         if day<=event_cut and k not in erased]
    def priority(item):
        d,k,b=item
        e=decode(b)
        return d, 0 if e and e.role=="anchor" else 1,k
    order=sorted(ids,key=priority)
    # Order among several active mutations on the same day is not known.
    nonanchor_days=set()
    for d,k,b in order:
        e=decode(b)
        if not e:
            return Snapshot("unsupported")
        if e.role not in ("anchor","ignore"):
            if d in nonanchor_days:
                return Snapshot("unsupported")
            nonanchor_days.add(d)
    string=". ".join(b for _,_,b in order)+"."
    q2=f"What is the final amount for {q['who']} in {q['unit']}?"
    p=execute(string,q2)
    if p.status!="unsupported" and not check_arithmetic(p.trace,p,q["who"],UNITS[q["unit"]][1]):
        raise ArithmeticError("transition witness failed")
    return Snapshot(p.status,p.amount,tuple(k for _,k,_ in order),tuple(sorted(erased)))
