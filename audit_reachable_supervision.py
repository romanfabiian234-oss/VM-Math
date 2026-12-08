"""Offline check: do later GSM reference operands still exist in the predicted register bank?"""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_rollout_error_position import matches
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import pack
from neural_trace_corpus import annotation,mentions
from train_constant_planner import CORE,batch,prepare


OPS=(add,sub,mul,truediv)


def role(gen,reference,observed,constants,reference_values):
    """No intervention or neural score changes; exact arithmetic audits state compatibility."""
    slots={i:x for i,x in enumerate(observed)}
    slots.update({MENTIONS+i:x for i,x in enumerate(constants)})
    expected=dict(slots)
    expected.update({CORE+i:x for i,x in enumerate(reference_values)})
    ended=False
    agree=True
    diagnostics=[]
    for j,(g,l,r) in enumerate(reference):
        def side(refs):
            return any(key in slots and key in expected and slots[key]==expected[key] for key in refs)
        op,li,ri=gen[j]
        reachable=not ended and side(l) and side(r)
        needs_register=any(k>=CORE for k in (*l,*r))
        same=matches(gen[j],reference[j]) and not ended
        keys=[f"depth_{j}", "uses_register" if needs_register else "input_only"]
        if agree: keys.append("strict_prefix_correct")
        else: keys.append("strict_prefix_departed")
        if ended: keys.append("after_model_stop")
        diagnostics.append((keys,reachable,same))
        agree=agree and same
        if ended or op==4:
            ended=True
            continue
        if 0<=op<4 and li in slots and ri in slots:
            try:
                slots[CORE+j]=OPS[op](slots[li],slots[ri])
            except ZeroDivisionError:
                pass
    end=len(reference)-1
    may_stop=not ended and slots.get(CORE+end)==reference_values[end]
    return diagnostics,may_stop,agree,not ended and gen[len(reference)][0]==4


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    t,cpu=perf_counter(),process_time()
    vocab,constants,d,ids=prepare(a.gsm,include_source_ids=True)
    r=read(a.gsm,"train")
    ix=ids["enhanced"][a.partition]
    if a.partition=="train":
        ix=ix[:a.limit]
    rows=d["enhanced"][a.partition][:len(ix)]
    side=[]
    for i in ix:
        q=r[i]["question"]
        _,ref=annotation(q,r[i]["answer"],word_numbers=True,constants=constants)
        seen=[v for _,v in mentions(q,words=True)]
        side.append((seen,[z.result for z in ref]))
    out=[]
    for w in a.weights:
        net,v,c=load_checkpoint(w)
        if v[:len(vocab)]!=vocab or c["arm"]!="enhanced":
            raise ValueError("incompatible checkpoint and structural held encoding")
        counts=defaultdict(Counter)
        halt=Counter()
        for k in range(0,len(rows),64):
            group=rows[k:k+64]
            x,p,m,*_=batch([(t,h,[]) for t,h,_ in group],np.arange(len(group)))
            lines=pack(*net(x,p,m,LIMIT))
            for j,(line,(_,_,gold)) in enumerate(zip(lines,group,strict=True)):
                o,tgt=side[k+j]
                info,possible,match,chosen=role(line,gold,o,constants,tgt)
                for dims,reach,same in info:
                    for dim in ("overall",*dims):
                        z=counts[dim]
                        z["labels"]+=1;z["numerically_reachable"]+=reach
                        z["same_predicted_pointer_action"]+=same
                        z["matched_but_numerically_stale"]+=same and not reach
                halt["gold_endings"]+=1;halt["existing_expected_final_value"]+=possible
                halt["complete_strict_prefix"]+=match
                halt["model_stop_on_gold_index"]+=chosen
                halt["stop_after_expected_value"]+=possible and chosen
        out.append(dict(seed=c["seed"],weights=w.name,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                        labels=dict(counts),stop=halt))
    return dict(rows=len(rows),partition=a.partition,source_ids_sha256=sha256(json.dumps(ix,separators=(",",":")).encode()).hexdigest(),
                results=out,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu,
                scope="numeric reachability diagnostic on reference pointer slots; does not certify semantic correctness or supply answers")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--partition",choices=("train","held"),default="held")
    p.add_argument("--limit",type=int,default=1200)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
