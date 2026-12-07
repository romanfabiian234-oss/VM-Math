"""Explicit time window and scope around controlled ledger events."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from narrative_ground import NAME,UNIT,UNITS,Source,clean,ledger,query,source,split_clauses

AFTER=r"after the question's closing time , (?P<body>.+)"
DAY=r"on day (?P<d>[0-9]{1,3}) , (?P<body>.+)"
TIMED_QUERY=rf"(?:what is|state) the amount for (?P<who>{NAME}) in (?P<unit>{UNIT}) at the end of day (?P<d>[0-9]{{1,3}}) \?"


@dataclass(frozen=True)
class Window:
    status:str
    amount:Q|None=None
    controls:tuple=()


def split(text):
    return split_clauses(text)


def plain_with_scope(text,question):
    t=query(question)
    if t is None or len(text)>2000:
        return None
    who,(dim,scale)=t
    rows=[]
    for x in split(text):
        m=re.fullmatch(AFTER,clean(x))
        if m:
            # The window is explicit; a matched, well-formed event contributes nothing.
            event=source(m["body"],who)
            if event.role=="unknown":
                return None
            rows.append(Source("ignore",None,None,event.entity))
        else:
            rows.append(source(x,who))
    return ledger(rows,dim,scale)


def timed(text,question):
    q=re.fullmatch(TIMED_QUERY,clean(question))
    if q is None or len(text)>4000:
        return Window("unsupported")
    cutoff=int(q["d"])
    dim,scale=UNITS[q["unit"]]
    days={}
    evidence=[]
    for i,x in enumerate(split(text)):
        d=re.fullmatch(DAY,clean(x))
        if d is None:
            return Window("unsupported")
        day=int(d["d"])
        s=source(d["body"],q["who"])
        if day>cutoff:
            evidence.append((i,day,"outside",None))
            continue
        evidence.append((i,day,s.role,s.quantity))
        if s.role=="ignore":
            continue
        if (s.role=="unknown" or s.dimension!=dim
            or dim=="count" and s.quantity.denominator!=1):
            return Window("unsupported")
        a,b=days.setdefault(day,([],Q(0)))
        if s.role=="anchor":
            a.append(s.quantity)
        else:
            days[day]=a,b+(s.quantity if s.role=="add" else -s.quantity)
    result=None
    for day,(start,delta) in sorted(days.items()):
        if len(start)>1 or start and result is not None:
            return Window("unsupported")
        if start:
            result=start[0]
        if result is None:
            return Window("unsupported")
        result+=delta
        if result<0:
            return Window("unsupported")
    if result is None:
        return Window("unsupported")
    return Window("proved",result/scale,tuple(evidence))
