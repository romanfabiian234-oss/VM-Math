"""Read only defensible clauses; never claim absence from unread text."""
from dataclasses import dataclass
import re

from proofwriter_owa import (TERMS_WIDE,Unsupported,closure,decide,parse_query,parse_theory)

DIRECT=re.compile(rf'(?P<s>{TERMS_WIDE}) (?P<verb>is|are) (?P<tail>.+)')
ADJS=re.compile(r'[a-z]{2,28}(?:(?:,\s*(?:and\s+)?|\s+and\s+)[a-z]{2,28}){1,8}')
OTHER={'is','are','not','or','that','as','when','isnt','also','often','said','arguably','seems','unless','only'}


@dataclass(frozen=True)
class Read:
    facts:tuple
    rules:tuple
    unread:int
    total:int


def normalize(s):
    m=DIRECT.fullmatch(s)
    if not m:
        return s
    tail=m['tail'].removeprefix('also ').removeprefix('both ')
    # A list must contain an explicit conjunction and simple predicates.
    # Do not strip qualifications ("seems", "maybe", "said", etc.).
    if ADJS.fullmatch(tail) and ' and ' in tail:
        items=[x.strip() for x in re.split(r',\s*(?:and\s+)?|\s+and\s+',tail)]
        if not any(x in OTHER for x in items):
            tail=' and '.join(items)
    return f"{m['s']} {m['verb']} {tail}"


def read_partial(text,repair=False):
    if not isinstance(text,str) or not text.endswith('.') or len(text)>3500:
        return Read((),(),1,1)
    facts=[]
    rules=[]
    sentences=text[:-1].split('. ')
    fail=0
    for s in sentences:
        try:
            a,b=parse_theory((normalize(s) if repair else s)+'.',wide=True)
        except Unsupported:
            fail+=1
            continue
        facts.extend(a)
        rules.extend(b)
    return Read(tuple(facts),tuple(rules),fail,len(sentences))


def scope(read,query):
    try:
        q=parse_query(query,wide=True)
        status=decide(closure(read.facts,read.rules,extra=(q,)),q)
    except Unsupported:
        return 'unsupported'
    if not read.unread:
        return status
    return {'proved':'local-support','refuted':'local-opposition','inconsistent':'local-conflict',
            'unknown':'unread'}.get(status,'unread')
