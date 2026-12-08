"""Offline arithmetic-domain coverage from verified action references."""
import argparse
from collections import Counter
import json
from operator import add,sub,mul,truediv
from pathlib import Path

from learned_trace_planner import MENTIONS,split


def categories(op,a,b,r):
    tags=set()
    if op==3:
        tags.add("division")
    if op==2 and a.denominator==b.denominator==1 and min(abs(a),abs(b))>=10:
        tags.add("multidigit_times")
    for x in (a,b,r):
        if x.denominator!=1:
            tags.add("fraction")
        if x<0:
            tags.add("signed")
        if abs(x)>=10**8:
            tags.add("width")
    return tags


def run(path):
    _,panels,_,truth=split(path,include_records=True)
    metrics={}
    for key,rows in panels.items():
        joint=Counter()
        present=Counter()
        steps=Counter()
        for (_,_,trace),(e,gold) in zip(rows,truth[key],strict=True):
            mem={i:v for i,v in enumerate(e)}
            tags=set()
            for j,(o,l,r) in enumerate(trace):
                a=mem[l[0]]
                b=mem[r[0]]
                x=(add,sub,mul,truediv)[o](a,b)
                assert all(mem[i]==a for i in l) and all(mem[i]==b for i in r)
                mem[MENTIONS+j]=x
                defects=categories(o,a,b,x)
                tags|=defects
                steps.update(defects)
            assert x==gold
            present.update(tags)
            joint["+".join(sorted(tags)) or "original_domain"]+=1
        metrics[key]=dict(n=len(rows),features_per_task=present,features_per_step=steps,exact_combinations=joint)
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.data),indent=2))
