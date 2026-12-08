"""Identify training-only supervision lost because a value is not a numeral span."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from learned_gsm_baseline import read
from neural_trace_corpus import Unresolved,annotation


def even(q):
    # This diagnostic split uses only official train and disjoint questions.
    return hashlib.sha256(q.strip().lower().encode()).digest()[0]%5!=0


def sample(rows,words=False,constants=()):
    statuses=Counter()
    missing=Counter()
    constant_usage=Counter()
    for row in rows:
        try:
            spans,trace=annotation(row["question"],row["answer"],word_numbers=words,constants=constants)
            statuses["checked"]+=1
            for t in trace:
                for k in set(t.left_slots+t.right_slots):
                    ix=k-len(spans)
                    if 0<=ix<len(constants):
                        constant_usage[str(constants[ix])]+=1
        except Unresolved as e:
            statuses[str(e)]+=1
            if e.operand is not None:
                missing[str(e.operand)]+=1
    return dict(n=len(rows),counts=statuses,missing=missing.most_common(30),used_constants=constant_usage)


def run(path):
    train=read(path,"train")
    fit=[r for r in train if even(r["question"])]
    check=[r for r in train if not even(r["question"])]
    first=sample(fit,True)
    keys=[Fraction(k) for k,n in first["missing"] if n>=5][:12]
    return dict(constants=[str(k) for k in keys],
                fit={"digits":sample(fit),"word_numbers":first,"constants":sample(fit,True,keys)},
                held={"digits":sample(check),"word_numbers":sample(check,True),
                      "constants":sample(check,True,keys)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.data),indent=2))
