"""Aggregate word coverage without publishing text or individual predictions."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from audit_constant_planner_external import goal_pairs
from audit_question_sensitivity import source
from learned_gsm_baseline import read,tokens


def summarize(texts,v):
    words=[[t for t in tokens(s) if t.isalpha()] for s in texts]
    missing=[sum(t not in v for t in r) for r in words]
    return dict(n=len(texts),lexical=sum(map(len,words)),unknown=sum(missing),
                rows_with_unknown=sum(n>0 for n in missing),median_unknown=statistics.median(missing))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("svamp",type=Path)
    p.add_argument("weights",type=Path)
    a=p.parse_args()
    with np.load(a.weights,allow_pickle=False) as z:
        vocab=set(z["vocab"].tolist())
    corpora={k:[r["question"] for r in read(a.gsm,k)] for k in ("train","test")}
    corpora["svamp"]=[r["Body"]+" "+r["Question"] for r in source(a.svamp)]
    corpora["goal_pairs"]=[r["question"] for r in goal_pairs()]
    print(json.dumps({k:summarize(v,vocab) for k,v in corpora.items()},indent=2))
