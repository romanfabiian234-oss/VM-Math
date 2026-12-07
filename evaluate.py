"""Evaluate exact rational answers and programs. Fit early-exit threshold on calibration only."""
from pathlib import Path
import argparse
import json
import time
import hashlib

import numpy as np

from tasks import panel,SPLITS
from vmmath import parse,features,predict,execute,load_model,OPS


def measure(p, meta, name, threshold=None, failures=None):
    data=list(panel(name))
    parsed=[parse(d.prompt) for d in data]
    x=np.stack([features(s,meta["style"]) for _, toks in parsed for s,_ in toks])
    begin=time.perf_counter()
    y,conf,counts=predict(p,x,meta["depth"],threshold)
    inference_seconds=time.perf_counter()-begin
    correct=exact_program=correct_clauses=undefined=0
    j=0
    for d,(a,rows) in zip(data,parsed):
        m=len(rows)
        labels=tuple(int(i) for i in y[j:j+m]); j+=m
        exact_program+=labels==d.labels
        correct_clauses+=sum(x==y for x,y in zip(labels,d.labels))
        try:
            got=str(execute(a,[(OPS[i],r[1]) for i,r in zip(labels,rows)]))
        except ZeroDivisionError:
            got=None
            undefined+=1
        correct+=got==d.answer
        if failures is not None and got!=d.answer and len(failures)<12:
            failures.append({"question":d.prompt,"gold":d.answer,"predicted":got,
                             "program_gold":[OPS[i] for i in d.labels],
                             "program_predicted":[OPS[i] for i in labels]})
    return {"n":len(data),"correct":correct,"exact_programs":exact_program,"clauses":len(y),
            "correct_clauses":correct_clauses,"undefined":undefined,"mean_depth":float(counts.mean()),
            "batch_inference_sec":inference_seconds,
            "panel_sha256":hashlib.sha256(json.dumps(data).encode()).hexdigest()}


def evaluate(path, split_names):
    p,meta=load_model(path)
    fixed_cal=measure(p,meta,"calibration")
    sweep=[]
    if meta["depth"]>1:
        for t in (.65,.80,.90,.95,.98,.995):
            sweep.append((t,measure(p,meta,"calibration",t)))
    acceptable=[(t,v) for t,v in sweep if v["correct"]>=fixed_cal["correct"]
                and v["exact_programs"]>=fixed_cal["exact_programs"]]
    cutoff=min(acceptable,key=lambda a:(a[1]["mean_depth"],a[0]))[0] if acceptable else None
    result={"checkpoint":path.name,"contract":meta,"threshold":cutoff,"calibration":fixed_cal,
            "calibration_sweep":[{"threshold":t,**m} for t,m in sweep],"tests":{}}
    for n in split_names:
        failures=[]
        row={"fixed":measure(p,meta,n,failures=failures),"misses_sample":failures}
        if cutoff is not None:
            row["adaptive"]=measure(p,meta,n,cutoff)
        result["tests"][n]=row
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibration-only",action="store_true")
    args=parser.parse_args()
    result=evaluate(args.checkpoint,[] if args.calibration_only else list(SPLITS)[1:])
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"checkpoint":result["checkpoint"],"exit":result["threshold"],
                      "fixed":{k:[v["fixed"]["correct"],v["fixed"]["n"]] for k,v in result["tests"].items()}}))
