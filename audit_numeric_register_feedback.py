"""Evaluate matched numeric-feedback keys without references in the route."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_rollout_error_position import matches
from audit_stop_attribution import first_departure
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from neural_trace_corpus import mentions
from train_constant_planner import CORE,batch,prepare
from train_numeric_register_feedback import Feedback,answer,load_arithmetic,project


def codec(path,expected,w,aa,dd,role):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if (meta["arm"]!=role or meta["base_sha256"]!=expected or meta["arithmetic_sha256"]!=aa
                or meta["division_sha256"]!=dd):
            raise ValueError("study weights not matched")
        x=project(w)
        x.load_state_dict({"weight":torch.from_numpy(z["weight"].copy())},strict=True)
    return x.eval(),meta


class SingleDecisionFeedback(Feedback):
    def affect(self,k,j):
        # Keep both competing conditions numerically identical before step 2.
        return super().affect(k,j) if j==2 else k


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    tic,cpu=perf_counter(),process_time()
    voc,cons,d,ids=prepare(a.gsm,include_source_ids=True)
    raw=read(a.gsm,"train")
    samples=d["enhanced"]["held"];ii=ids["enhanced"]["held"]
    quantities=[[z[1] for z in mentions(raw[j]["question"],words=True)] for j in ii]
    net,v,c=load_checkpoint(a.base)
    if v!=voc:raise ValueError("base vocabulary differs")
    arith=load_arithmetic(a.arithmetic,a.division)
    sha=sha256(a.base.read_bytes()).hexdigest()
    ash=sha256(a.arithmetic.read_bytes()).hexdigest();dsh=sha256(a.division.read_bytes()).hexdigest()
    try_width=c.get("triplet_width",96)
    u,cl=codec(a.control,sha,try_width,ash,dsh,"control")
    b,al=codec(a.actual,sha,try_width,ash,dsh,"actual")
    if {k:v for k,v in al.items() if k!="arm"}!={k:v for k,v in cl.items() if k!="arm"}:
        raise ValueError("different train scope")
    result={}
    off=None
    for arm,netcodec in (("off",b),("control",u),("actual",b),("permuted",b)):
        cache={};counts=Counter();matches_ids=set();first_ids=set();steps=[]
        for p in range(0,len(samples),64):
            block=samples[p:p+64];qty=quantities[p:p+64]
            t,m,usable,*_=batch([(x,y,[]) for x,y,_ in block],np.arange(len(block)))
            if arm=="off":
                r=net(t,m,usable,LIMIT);st={}
            else:
                r,st=answer(net,netcodec,arm,arith,cons,t,m,usable,LIMIT,qty,cache)
            counts.update(st)
            steps.append(tuple(z[:,0].clone() for z in r))
            pred=pack(*r)
            for k,(route,(_,_,gold)) in enumerate(zip(pred,block,strict=True)):
                j,why=first_departure(route,gold)
                counts["held_rows"]+=1
                counts["first_operator"]+=route[0][0]==gold[0][0]
                counts["after_correct_first"]+=j>0
                if j>0:first_ids.add(p+k)
                counts["records_with_two_exact"]+=j>=2
                if why=="exact_stop":
                    counts["full_program"]+=1;matches_ids.add(p+k)
        if off is None:off=steps
        elif any(any(not torch.equal(x,y) for x,y in zip(v,w,strict=True)) for v,w in zip(off,steps,strict=True)):
            raise ValueError("early decision changed before any numeric feedback")
        result[arm]=dict(counts=counts,full_indices=sorted(matches_ids),first_indices=sorted(first_ids))
    # Single decision intervention on one fixed-depth state. Up to this point
    # the actual/permuted arms have identical states, inputs, and scores.
    causal=Counter()
    for p in range(0,len(samples),64):
        block=samples[p:p+64];qty=quantities[p:p+64]
        t,m,usable,*_=batch([(x,y,[]) for x,y,_ in block],np.arange(len(block)))
        ctx=net.planner_context(t,m,usable)
        left=SingleDecisionFeedback(arith,b,"actual",qty,cons,{})
        right=SingleDecisionFeedback(arith,b,"permuted",qty,cons,{})
        ra=net.rollout_context(ctx,usable,3,register_feedback=left)
        rp=net.rollout_context(ctx,usable,3,register_feedback=right)
        if any(not torch.equal(u[:,:2],v[:,:2]) for u,v in zip(ra,rp,strict=True)):
            raise ValueError("causal path's earlier decisions differ")
        for k,(x,y,(_,_,gold)) in enumerate(zip(pack(*ra),pack(*rp),block,strict=True)):
            vals=[v[k] for v in left.history[:2]]
            if any(v is None for v in vals) or vals[0]==vals[1] or len(gold)<3:continue
            if not all(matches(u,v) for u,v in zip(x[:2],gold[:2],strict=True)):continue
            if not any(i>=CORE for i in (*gold[2][1],*gold[2][2])):continue
            causal["eligible"]+=1
            a1,b1=matches(x[2],gold[2]),matches(y[2],gold[2])
            causal["actual_exact"]+=a1;causal["permuted_exact"]+=b1
            causal["changed"]+=x[2]!=y[2]
    ref=result["control"]["counts"];actual=result["actual"]["counts"]
    gate=actual["full_program"]-ref["full_program"]>=5 and actual["after_correct_first"]>=ref["after_correct_first"]
    return dict(seed=c["seed"],arms=result,stage2_causal=causal,pass_seed_gate=gate,prefeedback_bit_exact=True,
                held_ids_sha256=sha256(json.dumps(ii,separators=(",",":")).encode()).hexdigest(),
                wall_seconds=perf_counter()-tic,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","base","control","actual"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
