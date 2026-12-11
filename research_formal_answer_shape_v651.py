"""Exact-label census and leakage-resistant root admission for answer shape."""
import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from experiment_queue import atomic

SOURCES=("formal_math500","minif2f_solving","putnam_solving")


def top_level(typ):
    depth=0
    sides=[]
    for ch in typ:
        if ch in "([{": depth+=1
        if ch in ")]}": depth-=1
        if not depth and ch in "→×": sides.append(ch)
    return sides


def shape(t):
    t=t.strip()
    sides=top_level(t)
    if "→" in sides: return "function"
    if "×" in sides: return "compound"
    if re.match(r"^Set\b",t): return "set"
    if t in ("Prop","Bool"): return "proposition"
    if re.match(r"^(?:List|Finset|Multiset|Matrix|EuclideanSpace|Sym|Finsupp)\b",t): return "compound"
    if t in ("ℝ","ℕ","ℤ","ℚ","ℂ","ℕ+","NNReal","ℝ≥0","ℤˣ") or re.match(r"^(?:Fin|ZMod)\b",t):
        return "scalar"
    return "other"


def normalize(s):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold()))


def load(path):
    raw=[json.loads(line) for line in path.read_text().splitlines()]
    allowed={"source","id","problem","atype"}
    assert all(set(x)==allowed for x in raw)
    assert len({(x["source"],x["id"]) for x in raw})==len(raw)
    return raw


def parse(raw):
    seen={}
    for x in raw:
        key=normalize(x["problem"])
        seen.setdefault(key,[]).append(x)
    # Avoid label shopping or data-dependent source selection: all repeated normalized
    # representations, even singleton-label repetitions, are excluded as a group.
    pure=[v[0] for v in seen.values() if len(v)==1 and normalize(v[0]["problem"])]
    tally=collections.Counter()
    for grp in seen.values():
        tally["exact_repeat_rows"]+=len(grp) if len(grp)>1 else 0
        if len(grp)>1:
            tally["exact_repeat_groups"]+=1
            tally["across_source_exact_groups"]+=len({x["source"] for x in grp})>1
            tally["exact_group_shape_disagreement"]+=len({shape(x["atype"]) for x in grp})>1
    return pure,dict(tally)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    args=p.parse_args()
    raw=load(args.inputs)
    pure,dup=parse(raw)
    hist={}
    for domain in SOURCES:
        d=[x for x in pure if x["source"]==domain]
        vals=collections.Counter(shape(x["atype"]) for x in d)
        hist[domain]=dict(admitted=len(d),declared_shapes=dict(vals))
    atomic(args.out,dict(route="pin_and_audit_declared_output_types_not_math_accuracy",
        pin="3e8bafd18a080fe01263ff93b9c3db78d993e1a1",
        input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        total_rows=len(raw),sources=hist,duplicates=dup,no_answer_or_lean_statement_input=True))
if __name__=="__main__":
    main()
