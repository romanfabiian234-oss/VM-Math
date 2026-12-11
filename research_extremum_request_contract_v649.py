"""Frozen directional role baseline: requested answer type, not math solver."""
import argparse
import collections
import json
import re
from pathlib import Path

from experiment_queue import atomic

TERMS={
 "upper bound":r"\bupper bound\b",
 "lower bound":r"\blower bound\b",
 "supremum":r"\b(?:supremum|suprema|sup|least upper bound)\b",
 "infimum":r"\b(?:infimum|infima|inf|greatest lower bound)\b",
 "maximum":r"\b(?:maximum|maxima|max|largest|greatest element)\b",
 "minimum":r"\b(?:minimum|minima|min|smallest|least element)\b",
}
PATTERNS={k:re.compile(v) for k,v in TERMS.items()}
VERBS=r"prove|show|find|compute|determine|give|exhibit|construct|decide|state|define|evaluate|list"
BOUND=r"least upper bound|greatest lower bound"
UNCERTAIN=r"if (?:it|they|one) (?:does not |do not )?exist[s]?|whether|if any|if possible|when they exist"


def terms(s):
    s=re.sub(BOUND,lambda m:"supremum" if m[0].startswith("least") else "infimum",s)
    return sorted(k for k,p in PATTERNS.items() if p.search(s))


def scoped(s):
    s=s.lower().replace("–","-")
    # Separate explicit statement or construction verbs from preceding premises.
    s=re.split(r"(?:hint|note|remark)\s*:",s,maxsplit=1)[0]
    anchors=list(re.finditer(r"\b("+VERBS+r")\b",s))
    chunks=[]
    prev=None
    for m in anchors:
        if prev is not None and " to " not in s[prev.end():m.start()][-4:]:
            chunks.append((prev[1],s[prev.end():m.start()]))
        prev=m
    if prev is not None: chunks.append((prev[1],s[prev.end():]))
    found=[]
    for verb,arg in chunks:
        if verb in ("show","prove"):
            kind="proof"
        elif verb in ("construct","exhibit") or re.match(r"(?:\s+)(?:a |an )?(?:example|counterexample|set|function|sequence|ordering)\b",arg):
            kind="construct"
        elif verb=="define" or re.search(r"\bdefinitions?\b",arg):
            kind="definition"
        elif verb=="decide" or re.search(r"\bwhether\b",arg):
            kind="decide"
        elif verb in ("find","compute","determine","evaluate","list"):
            kind="value"
        else:
            continue
        # Existing facts in preposed dependent clauses are not goals.
        arg=re.sub(r"^\s*(?:that\s+)?(?:given|if|assuming)\s+[^,]+,","",arg)
        roles=terms(arg)
        if kind in ("value","decide") and not roles:
            continue
        found.append([kind,roles,bool(re.search(UNCERTAIN,arg))])
    return found


def broad(s):
    s=s.lower()
    kind="proof" if re.search(r"\b(?:show|prove)\b",s) else "value"
    return [[kind,terms(s),bool(re.search(UNCERTAIN,s))]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path)
    args=p.parse_args()
    dev=[
      ("The minimum is known. Compute the supremum.", [["value",["supremum"],False]]),
      ("Prove that the maximum is attained.", [["proof",["maximum"],False]]),
      ("Find the minimum and maximum, if they exist.", [["value",["maximum","minimum"],True]]),
      ("Show that its upper bound is not a maximum. Find the supremum.", [["proof",["maximum","upper bound"],False],["value",["supremum"],False]]),
      ("Construct a set that has no least upper bound.", [["construct",["supremum"],False]]),
      ("Since the infimum is known, determine whether the maximum exists.", [["decide",["maximum"],True]]),
      ("Define the greatest lower bound.", [["definition",["infimum"],False]]),
      ("Find the infimum. Hint: consider the maximum of the reflection.", [["value",["infimum"],False]]),
      ("Give a counterexample to existence of a maximum.", [["construct",["maximum"],False]]),
      ("Compute the least upper bound or report if it does not exist.", [["value",["supremum"],True]]),
      ("The supremum is fixed. Count the tied points.", []),
      ("The infimum is an assumption. Show that all values are rational.", [["proof",[],False]]),
    ]
    rows=([("own",s,g) for s,g in dev] if args.inputs is None else json.loads(args.inputs.read_text()))
    stats=collections.defaultdict(collections.Counter)
    for author,s,gold in rows:
        a,b=broad(s),scoped(s)
        stats[author]["n"]+=1
        stats[author]["broad_exact"]+=a==gold
        stats[author]["focused_exact"]+=b==gold
        stats[author]["focused_abstained"]+=not b
        stats[author]["focused_unrequested_role"]+=any(r not in {r for x in gold for r in x[1]} for x in b for r in x[1])
    atomic(args.out,dict(route="frozen_answer_role_routing_no_model_training",
                         stats={k:dict(v) for k,v in stats.items()}))
if __name__=="__main__":
    main()
