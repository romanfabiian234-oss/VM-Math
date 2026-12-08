"""Check feasibility of narrow typed targets on GSM8K TRAIN only.

This emits counts, not labels or training data. Strict matches are
candidates for further semantic review, not accepted questions.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

TRAIN_PIN="17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
WORD=r"[a-z]+(?:[ -][a-z]+){0,2}"
COUNT=r"(?P<n>[1-9][0-9]{0,3})"
MONEY=r"\$(?P<r>[1-9][0-9]{0,3}(?:\.[0-9]{1,2})?)"
RATE=r"(?P<r>[1-9][0-9]{0,3})"
ACTOR=r"(?P<actor>[A-Z][a-z]{2,14})"
ACTOR_DENY={"She","They","Each","There","Then","This","When","After","Before","That","Now"}
GROUP=r"(?P<container>boxes|bags|baskets|packs|cartons|crates)"
CONTAINER={"boxes":"box","bags":"bag","baskets":"basket","packs":"pack",
           "cartons":"carton","crates":"crate"}
PURCHASE=r"(?:bought|buys|purchased|purchases)"
POSSESS=r"(?:has|had|bought|buys|received|receives)"
ITEM=r"(?P<unit>"+WORD+r")"
FORMS={
    "price":(
        re.compile(rf"\b{ACTOR}\s+{PURCHASE}\s+{COUNT}\s+{ITEM}\s+(?:at|for)\s+{MONEY}\s+(?:each|apiece)\b"),
        re.compile(rf"\b{ACTOR}\s+{PURCHASE}\s+{COUNT}\s+{ITEM}[.!]\s+Each\s+"
                   rf"(?P<singular>{WORD})\s+(?:cost|costs)\s+{MONEY}\b")),
    "grouped_count":(
        re.compile(rf"\b{ACTOR}\s+{POSSESS}\s+{COUNT}\s+{GROUP}\s+(?:of|with)\s+"
                   rf"{RATE}\s+{ITEM}\s+(?:each|in each)\b"),
        re.compile(rf"\b{ACTOR}\s+{POSSESS}\s+{COUNT}\s+{GROUP}\s+of\s+{ITEM}[.!]\s+Each\s+"
                   rf"(?P<singular>box|bag|basket|pack|carton|crate)\s+(?:has|had|contains|contained)\s+{RATE}\b")),
    "paid_hours":(
        re.compile(rf"\b{ACTOR}\s+(?:worked|works)\s+{COUNT}\s+hours?\s+(?:at|for)\s+"
                   rf"{MONEY}\s+(?:an hour|per hour)\b"),),
}
# Unscoped condition or negation in the matching sentence changes the claim.
RISK=re.compile(r"\b(if|would|could|might|unless|only|not|never|almost|about|discount|return|refund|"
                r"dozen|score|hundred|pair|set|trays?|respectively|and|or)\b",re.I)
EQUATION=re.compile(r"\s*([0-9]+(?:\.[0-9]+)?)\s*\*\s*([0-9]+(?:\.[0-9]+)?)"
                    r"\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*")
SENTENCE_BREAK=re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def eligible(row):
    q=row["question"].strip()
    boundaries=list(SENTENCE_BREAK.finditer(q))
    work,answer=row["answer"].rsplit("####",1)
    actions=re.findall(r"<<([^<>]+)>>",work)
    if not boundaries or not q.endswith("?") or not 2<=len(actions)<=5:
        return None
    try:
        final=Fraction(answer.replace(",","").strip())
    except (ValueError,ZeroDivisionError):
        return None
    first=EQUATION.fullmatch(actions[0])
    if first is None:
        first_values=None
    else:
        a,b,x=map(Fraction,first.groups())
        first_values=(a,b,x) if a*b==x else None
    return q[:boundaries[-1].end()],final,first_values


def bound(role,m,body,final,first):
    g=m.groupdict()
    if g["actor"] in ACTOR_DENY:
        return "non_name_actor"
    left=max((x.end() for x in SENTENCE_BREAK.finditer(body) if x.end()<=m.start()),default=0)
    right=next((x.start() for x in SENTENCE_BREAK.finditer(body) if x.start()>=m.end()),len(body))
    if RISK.search(body[left:right]):
        return "possible_qualifier"
    if "singular" in g:
        if role=="grouped_count" and CONTAINER[g["container"]]!=g["singular"]:
            return "different_container"
        if role=="price" and g["unit"] not in (g["singular"]+"s",g["singular"]+"es"):
            return "different_item"
    a,b=map(Fraction,(g["n"],g["r"]))
    if first is None or sorted((a,b))!=sorted(first[:2]) or first[2]!=a*b:
        return "no_matching_first_trace_multiplication"
    if first[2]==final or first[2] in (a,b) or a==b:
        return "not_an_independent_target"
    return "candidate_for_semantic_review"


def analyze(rows):
    loose,verified,rejected,rules={},Counter(),Counter(),Counter()
    covered=set()
    base=0
    for i,row in enumerate(rows):
        x=eligible(row)
        if x is None:
            continue
        base+=1
        body,final,first=x
        for family,forms in FORMS.items():
            for j,pattern in enumerate(forms):
                matches=list(pattern.finditer(body))
                loose.setdefault(family,set())
                if matches:
                    loose[family].add(i)
                if len(matches)>1:
                    rejected["multiple_same_rules"]+=1
                if len(matches)==1:
                    stopped=bound(family,matches[0],body,final,first)
                    if stopped=="candidate_for_semantic_review":
                        covered.add(i)
                        verified[family]+=1
                        rules[f"{family}.{j}"]+=1
                    else:
                        rejected[stopped]+=1
    all_loose=set().union(*loose.values()) if loose else set()
    return {"rows":len(rows),"with_separate_final_question_and_2_to_5_steps":base,
            "loose_cue_rows":{k:len(v) for k,v in loose.items()},
            "loose_cue_unique_sources":len(all_loose),"mechanically_verified_candidates":sum(verified.values()),
            "unique_verified_sources":len(covered),"candidate_families":verified,"forms":rules,
            "rejects":rejected,"ready_to_train":False,"unique_source_target":120,
            "note":"No candidate becomes a label until semantic review and a source-grouped leak audit."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_file",type=Path)
    a=p.parse_args()
    blob=a.train_file.read_bytes()
    if sha256(blob).hexdigest()!=TRAIN_PIN:
        p.error("expected the pinned training split; refuses all other splits")
    counts=analyze([json.loads(line) for line in blob.splitlines()])
    print(json.dumps({**counts,"input_sha256":TRAIN_PIN},sort_keys=True,indent=2))
