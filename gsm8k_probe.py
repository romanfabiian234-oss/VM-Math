"""Frozen inference-only probe on an externally supplied official GSM8K test file."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np

from word_bridge import LABELS,encode,execute,keyword,parse,routes,softmax
from vmmath import parse as v0_parse


def gold_answer(text):
    _,sep,ans=text.rpartition("####")
    if not sep:raise ValueError("missing official exact answer")
    return Fraction(ans.strip().replace(",",""))


def score(data,route):
    out={"n":len(data),"correct":0,"returned":0,"incorrect_answers":0,"abstained":0}
    for (text,gold),op in zip(data,route,strict=True):
        _,n,p=parse(text); pred=execute(op,n,p)
        if pred is None:out["abstained"]+=1
        else:
            out["returned"]+=1
            out["correct"]+=pred==gold
            out["incorrect_answers"]+=pred!=gold
    return out


def load_weights(path):
    with np.load(path,allow_pickle=False) as x:
        meta=json.loads(str(x["meta"]))
        if meta["schema"]!=1 or tuple(meta["labels"])!=LABELS:
            raise ValueError("inference contract mismatch")
        return meta,(x["A"],x["B"],x["bias"]),float(x["threshold"])


def labels(w,texts,role):
    x=np.stack([encode(t,role) for t in texts])
    a,b,c=w
    return softmax(np.tanh(x@a)@b+c)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--source-ref",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    body=a.data.read_bytes()
    data=[]
    for line in body.splitlines():
        e=json.loads(line)
        data.append((e["question"],gold_answer(e["answer"])))
    if len(data)!=1319 or len({t for t,_ in data})!=1319:
        p.error("expected all 1,319 distinct official GSM8K test problems")
    v0=0
    for t,_ in data:
        try:v0_parse(t); v0+=1
        except ValueError:pass
    start=time.perf_counter()
    simple=score(data,[keyword(t) for t,_ in data])
    simple["wall_s"]=time.perf_counter()-start
    result={"source":"https://github.com/openai/grade-school-math","source_ref":a.source_ref,
            "data_sha256":sha256(body).hexdigest(),"n":len(data),
            "v0_parseable":v0,"exactly_two_extractable_operands":sum(len(parse(t)[1])==2 for t,_ in data),
            "keyword":simple,"runs":[]}
    for f in sorted(Path("checkpoints").glob("words-*.npz")):
        meta,w,th=load_weights(f)
        start=time.perf_counter()
        y=labels(w,[t for t,_ in data],meta["role"])
        result["runs"].append({"weight":f.name,"sha256":sha256(f.read_bytes()).hexdigest(),
           "ungated":score(data,routes(y,0)),"gated":score(data,routes(y,th)),"wall_s":time.perf_counter()-start})
    result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
