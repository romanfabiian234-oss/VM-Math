"""Compare neural integer and fixed-point executors on identical model predictions."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint
from audit_fixedpoint_chain import actual_q
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_fixedpoint_chain import replay_decimal
from learned_gsm_baseline import Q,UNK,read,separate,tokens
from learned_trace_planner import LIMIT,MENTIONS,WORDS
from neural_paired_metrics import paired_changes
from neural_trace_corpus import mentions
from train_constant_planner import CORE,batch

CHECKS={37:{"gsm":50,"svamp":63,"asdiv":135},83:{"gsm":48,"svamp":61,"asdiv":161}}


def lookup_rows(raw,vocab):
    vocab={x:i for i,x in enumerate(vocab)}
    bank=[]
    skipped=0
    for i,r in enumerate(raw):
        q=r["question"]
        t=[Q,*[vocab.get(x,UNK) for x in tokens(q)]]
        ref=mentions(q,words=True)
        if len(t)>WORDS or not 1<=len(ref)<=MENTIONS:
            skipped+=1
            continue
        p=[1+len(tokens(q[:span[0]])) for span,_ in ref]
        if max(p)>=len(t):
            skipped+=1
            continue
        evidence=actual_q(q)
        values=tuple(x for _,x in ref)
        if tuple(map(Fraction,evidence))!=values:
            raise ValueError("formatted and original text evidence differ")
        try:
            target=Fraction(separate(r["answer"])[1])
        except (KeyError,ValueError,ZeroDivisionError):
            target=None
        bank.append((i,(t,p,[]),evidence,values,target))
    return bank,skipped


@torch.no_grad()
def score(net,vocab,cfg,rows,core,division):
    data,skipped=lookup_rows(rows,vocab)
    cached={}
    cached_new={}
    totals={"integer":Counter(input_out_of_scope=skipped),"fixedpoint":Counter(input_out_of_scope=skipped)}
    correct={k:set() for k in totals}
    wrong={k:0 for k in totals}
    t_old=t_new=0.
    for j in range(0,len(data),80):
        example=data[j:j+80]
        x,p,m,*_=batch([e[1] for e in example],np.arange(len(example)))
        predicted=[arr.argmax(-1).tolist() for arr in net(x,p,m,LIMIT)]
        plans=tuple(tuple(zip(*v,strict=True)) for v in zip(*predicted,strict=True))
        start=perf_counter()
        a=replay_all(plans,[e[3] for e in example],list(map(Fraction,cfg["constants"])),CORE,core,division,cache=cached)
        t_old+=perf_counter()-start
        start=perf_counter()
        b=replay_decimal(plans,[e[2] for e in example],CORE,core,division,constants=cfg["constants"],cache=cached_new)
        t_new+=perf_counter()-start
        for mode,out in (("integer",a),("fixedpoint",b)):
            for (state,value),e in zip(out,example,strict=True):
                totals[mode][state]+=1
                if state=="finished" and e[4] is not None:
                    if Fraction(value)==e[4]:
                        correct[mode].add(e[0])
                    else:
                        wrong[mode]+=1
    return dict(rows=len(rows),integer_correct=len(correct["integer"]),fixedpoint_correct=len(correct["fixedpoint"]),
                paired=paired_changes(correct["integer"],correct["fixedpoint"]),wrong_finished=wrong,status=totals,
                replay_integer_seconds=t_old,replay_fixedpoint_seconds=t_new)


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    net,v,cfg=load_checkpoint(a.weights)
    seed=cfg["seed"]
    if cfg.get("paired_replay")!="fixed-grad" or seed not in CHECKS or cfg.get("step_reading") or cfg.get("lexical_mode"):
        raise ValueError("use the published fixed-domain weights, not a different planner")
    core=arithmetic(a.arithmetic)
    divider=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("incompatible arithmetic checkpoint")
        divider.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    asdiv,filter_counts=verified_rows(a.asdiv,a.gsm)
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    res={k:score(net,v,cfg,rows,core,divider) for k,rows in
         dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv).items()}
    if {k:d["integer_correct"] for k,d in res.items()}!=CHECKS[seed]:
        raise ValueError("baseline parity failed")
    return dict(seed=seed,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                result=res,asdiv_filters=filter_counts,wall_seconds=perf_counter()-start,
                cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("gsm","svamp","asdiv","weights"):
        p.add_argument("--"+s,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),sort_keys=True,indent=2))
