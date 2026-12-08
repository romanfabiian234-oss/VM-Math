"""Do strong digit changes derail the planner before arithmetic? Offline only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny
from audit_constant_planner_external import load_checkpoint
from audit_quantity_role import load
from audit_rationale_blind import data_for
from audit_stop_attribution import first_departure
from learned_gsm_baseline import TOKEN,read
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from neural_trace_corpus import mentions
from train_constant_planner import batch,prepare


def transform(ids,text,mapping):
    """Same source alignment, number widths and token count, but altered digit IDs."""
    out=list(ids)
    for i,m in enumerate(TOKEN.finditer(text),start=1):
        if i>=len(ids):raise ValueError("question tokenizer alignment changed")
        if len(m[0])==1 and m[0] in "0123456789":
            out[i]=mapping[int(m[0])]
    return out


def prefix(program):
    for j,(o,_,_) in enumerate(program):
        if o==4:return program[:j]
    return program


def physical(text,g):
    """Conservative subset: uniquely pointed distinct explicit integers and one action."""
    visible=mentions(text,words=True)
    if len(g)!=1 or len(visible)!=len(mentions(text)) or len(visible)<2:return False
    values=[x for _,x in visible]
    o,l,r=g[0]
    # Date, denomination and fractional stories can legitimately require
    # magnitude information. Restrict to no duplicate/word-number cases.
    return o in (0,1,2,3) and len(set(values))==len(values) and (
        all(2<=x<=500 and x.denominator==1 for x in values) and
        sum(i<len(values) for i in l)==sum(i<len(values) for i in r)==1)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    v,_,d,idx=prepare(a.gsm,include_source_ids=True)
    allq=read(a.gsm,"train")
    q=[allq[j]["question"] for j in idx["enhanced"]["held"]]
    held=d["enhanced"]["held"]
    role,_=load(Path("data/role-grounding-pairs.json"),Deny(()))
    new,_=load(a.panel,Deny(()),pin=a.panel_sha,pairs=12)
    h=[j for j,(text,(_,_,g)) in enumerate(zip(q,held,strict=True)) if physical(text,g)]
    panels=dict(held=(held,q),one_action=([held[j] for j in h],[q[j] for j in h]),
        role=(data_for(v,role),[r["question"] for r in role]),
        blind=(data_for(v,new),[r["question"] for r in new]))
    enc={w:i for i,w in enumerate(v)}
    modes={"digit_permutation":tuple(enc[str(x)] for x in (7,3,6,2,8,4,9,0,1,5)),
           "same_digit":(enc["3"],)*10}
    results={}
    for p in a.weights:
        m,w,b=load_checkpoint(p)
        if v!=w:raise ValueError("different tokenizer")
        rec={}
        for name,(data,story) in panels.items():
            raw={}
            for mode,map_to in [("normal",None),*modes.items()]:
                counts=Counter()
                predictions=[]
                for offset in range(0,len(data),64):
                    selected=data[offset:offset+64]
                    sources=story[offset:offset+64]
                    thing=[(x if map_to is None else transform(x,txt,map_to),h,[])
                           for (x,h,_),txt in zip(selected,sources,strict=True)]
                    x,pointer,vis,*_=batch(thing,np.arange(len(thing)))
                    predictions.extend(pack(*m(x,pointer,vis,LIMIT)))
                for j,(path,(_,_,gold)) in enumerate(zip(predictions,data,strict=True)):
                    i,target=first_departure(path,gold)
                    counts["correct_first"]+=i>0
                    counts["exact_stop"]+=target=="exact_stop"
                    if mode!="normal":
                        base=raw["normal"][j]
                        counts["different_first_op"]+=path[0][0]!=base[0][0]
                        counts["different_first_tuple"]+=path[0]!=base[0]
                        counts["different_program"]+=prefix(path)!=prefix(base)
                raw[mode]=predictions
                rec.setdefault(name,dict(rows=len(data),counts={} ))["counts"][mode]=counts
        results[str(b["seed"])]=dict(sha256=sha256(p.read_bytes()).hexdigest(),panels=rec)
    return dict(results=results,panel_sha256=a.panel_sha,structural_scope="GSM8K TRAIN structural holdout; not model-independent",
                scope="digit codes changed in a frozen planner; out-of-distribution intervention measures reliance, not answer accuracy",
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","panel"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--panel-sha",required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
