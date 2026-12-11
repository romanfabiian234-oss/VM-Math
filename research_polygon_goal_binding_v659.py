"""Conservative typed routing for explicitly scoped counting requests."""
import argparse
import collections
import re
from pathlib import Path

from experiment_queue import atomic
from research_polygon_unordered_v657 import observables
from research_polygon_linear_observable_v658 import values

COUNT=r"(?:how many|count(?: the)?|what is the (?:number|cardinality) of|give the (?:count|cardinality) of)"
BOUNDARY=re.compile(r"(?:^|[.;?]\s+|\n)")
Q={
    "pair":r"\bordered pairs?\b|\bassignments? to both\b",
    "orbit":r"\bunordered pairs?\b|\b(?:swap|revers)(?:ping|ing|al) (?:the )?(?:order|two positions|coordinates)\b",
    "x":r"\b(?:values? of x|possible x(?: values)?|first coordinates?)\b",
    "y":r"\b(?:values? of y|possible y(?: values)?|second coordinates?)\b",
    "sum":r"\b(?:values? of (?:x\s*\+\s*y|the sum)|distinct sums?|possible totals?)\b",
    "diff":r"\b(?:values? of x\s*-\s*y|distinct differences?)\b",
}


def referents(s):
    return {k for k,r in Q.items() if re.search(r,s)}


def broad(text):
    refs=referents(text.lower())
    return next((k for k in Q if k in refs),"pair"),False


def scoped(text):
    m=text.lower()
    # Metadata and math are outside this router. Only an affirmative count directive
    # with explicit referent or exactly one definition for a named collection is accepted.
    chunks=[p.strip() for p in BOUNDARY.split(m) if p.strip()]
    picked=[]
    for part in chunks:
        i=re.match(COUNT+r"\b",part)
        if not i:
            continue
        suffix=part[i.end():]
        refs=referents(suffix)
        named=re.search(r"\b(?:set|collection)\s+([a-z])\b",suffix)
        if not refs and named:
            name=named[1]
            defs=[referents(ch) for ch in chunks if re.match(r"^let "+name+r" (?:denote|be)\b",ch)]
            if len(defs)==1:
                refs=defs[0]
        if len(refs)==1: picked.append(next(iter(refs)))
    mandatory=any(re.match(r"^(?:also )?(?:justify|prove|show why|explain why)\b",p) for p in chunks)
    known_alternate_request=any(re.match(r"^(?:list|exhibit|decide|find all|are there)\b",p) for p in chunks)
    if len(picked)!=1 or known_alternate_request:
        return None,mandatory
    return picked[0],mandatory


def expected(rows,box,hs):
    q=observables(rows,box,hs)
    ob={"pair":q["pairs"],"orbit":q["unordered_pairs"],"x":q["first_values"],"y":q["second_values"],
        "sum":values(rows,box,hs,(1,1)),"diff":values(rows,box,hs,(1,-1))}
    return ob


DEV=[
 ("How many ordered pairs are feasible?",("pair",False)),
 ("The ordered pairs are known. How many values of x appear?",("x",False)),
 ("We count ordered pairs elsewhere. Count the unordered pairs.",("orbit",False)),
 ("The possible x values are displayed. Give the count of possible y values.",("y",False)),
 ("Count distinct sums. Justify that none are omitted.",("sum",True)),
 ("What is the cardinality of the values of x-y?",("diff",False)),
 ("Let n denote the collection of possible x values. How many elements are in set n?",("x",False)),
 ("Let n be the ordered pairs. Count the members of collection n. Explain why.",("pair",True)),
 ("List the ordered pairs.",(None,False)),
 ("How many choices are there?",(None,False)),
 ("Count the ordered pairs. Count possible y values.",(None,False)),
 ("How many ordered pairs are there? Exhibit one.",(None,False)),
 ("Let n be the unordered pairs. Let n be the possible x values. Count the members of set n.",(None,False)),
]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    counts=collections.Counter()
    for text,goal in DEV:
        counts["scoped_exact"]+=scoped(text)==goal
        counts["global_exact"]+=broad(text)==goal
        counts["scoped_abstentions"]+=scoped(text)[0] is None
    atomic(a.out,dict(route="typed_goal_contract_frozen_before_counterfactuals",size=len(DEV),counts=dict(counts)))
if __name__=="__main__":
    main()
