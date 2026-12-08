"""Audit exact train-only values of intermediate registers with verified downstream use."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from time import perf_counter

from learned_gsm_baseline import read
from neural_trace_corpus import Unresolved,annotation
from train_constant_planner import CORE,prepare


def used_register_values(row,packed,constants):
    try:
        _,proof=annotation(row["question"],row["answer"],word_numbers=True,constants=constants)
    except Unresolved:
        return []
    steps=packed[-1]
    if len(proof)!=len(steps):
        raise ValueError("annotation layout changed")
    selected=set()
    for j,(_,l,r) in enumerate(steps):
        for ref in (l,r):
            if len(ref)==1 and CORE<=ref[0]<CORE+j:
                selected.add(ref[0]-CORE)
    out=[]
    for j in sorted(selected):
        v=proof[j].result
        if v.denominator==1 and 0<=v<10**8:
            n=int(v)
            out.append((j,n%10,(n//10)%10,len(str(n)),proof[j].op))
    return out


def audit(gsm):
    start=perf_counter()
    _,const,p,ids=prepare(gsm,include_source_ids=True)
    records=read(gsm,"train")
    train=ids["enhanced"]["train"]
    rows=p["enhanced"]["train"]
    prev=set(ids["enhanced"]["held"])
    if set(train)&prev:
        raise ValueError("holdout was not separated")
    stable=[];digits=Counter();tens=Counter();length=Counter();moves=Counter();sources=0
    for i,packed in zip(train,rows,strict=True):
        labels=used_register_values(records[i],packed,const)
        if labels:
            sources+=1
            stable.append((i,labels))
        for step,u,t,l,op in labels:
            digits[u]+=1;tens[t]+=1;length[l]+=1;moves[op]+=1
    def entropy(v):
        n=sum(v.values())
        return -sum((x/n)*log2(x/n) for x in v.values()) if n else 0.
    n=sum(digits.values())
    return dict(source_sha256=sha256((gsm/"train.jsonl").read_bytes()).hexdigest(),
                target_sha256=sha256(json.dumps(stable,separators=(",",":")).encode()).hexdigest(),
                train_rows=len(rows),candidate_sources=sources,targets=n,low_digit_histogram=digits,
                tens_digit_histogram=tens,magnitude_digits=length,operation_types=moves,
                low_digit_entropy_bits=entropy(digits),tens_digit_entropy_bits=entropy(tens),
                gate=n>=500 and sources>=300 and entropy(digits)>=2.,
                criterion={"min_targets":500,"min_sources":300,"min_low_digit_entropy_bits":2.},
                wall_seconds=perf_counter()-start,
                limitation="Exact math produces training labels only. No training or runtime arithmetic alteration.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    print(json.dumps(audit(a.gsm),sort_keys=True,indent=2))
