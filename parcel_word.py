"""Strict small English dialect for two-clue parcel word problems."""
from dataclasses import dataclass
from decimal import Decimal
import re

from ledger_joint import joint


START = "Some of the listed parcels were shipped. Each listed parcel can be shipped at most once."
END = "What is the total postage for the parcels that shipped?"
ID = r"(?P<name>[A-Z][0-9]{1,3})"
WEIGHT = r"(?P<weight>[0-9]{1,5}(?:\.[0-9]{1,3})?) (?P<unit>g|kg)"
COST = r"\$(?P<cost>[0-9]{1,5}(?:\.[0-9]{2})?)"
OBS = (
    re.compile(rf"Exactly (?P<count>[0-9]{{1,3}}) parcels shipped, weighing {WEIGHT} together\."),
    re.compile(rf"The shipped parcels weighed {WEIGHT} in total; (?P<count>[0-9]{{1,3}}) parcels shipped\."),
)
ITEM = (
    re.compile(rf"Parcel {ID} weighs {WEIGHT} and costs {COST} to ship\."),
    re.compile(rf"Shipping parcel {ID} costs {COST}; it weighs {WEIGHT}\."),
    re.compile(rf"For parcel {ID}, the postage is {COST} and the weight is {WEIGHT}\."),
)


@dataclass(frozen=True)
class Answer:
    status: str
    cents: tuple[int,int] | None


def grams(m):
    v=Decimal(m['weight'])*(1000 if m['unit']=='kg' else 1)
    return int(v) if v==int(v) else None


def match_full(patterns,text):
    return next((m for p in patterns if (m:=p.fullmatch(text))),None)


def solve(text, *, budget=4096):
    if not isinstance(text,str) or len(text)>12_000:
        return Answer('unsupported',None)
    lines=text.splitlines()
    if not (4<=len(lines)<=99 and lines[0]==START and lines[-1]==END):
        return Answer('unsupported',None)
    obs=match_full(OBS,lines[-2])
    if obs is None or grams(obs) is None:
        return Answer('unsupported',None)
    data=[]
    ids=set()
    for line in lines[1:-2]:
        m=match_full(ITEM,line)
        if not m or m['name'] in ids:
            return Answer('unsupported',None)
        weight=grams(m)
        if weight is None or weight<=0:
            return Answer('unsupported',None)
        ids.add(m['name'])
        data.append((1,weight,int(Decimal(m['cost'])*100)))
    count, weight = int(obs['count']), grams(obs)
    if count==0:
        return Answer('proved',(0,0)) if weight==0 else Answer('inconsistent',None)
    outcome=joint(tuple(data),(count,weight),budget=budget)
    return Answer(outcome.status,outcome.values)
