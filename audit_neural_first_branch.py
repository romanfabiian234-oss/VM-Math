"""Train a tiny answer-blind branch chooser and evaluate frozen neural plans."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch import nn

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint,goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read,separate
from neural_first_branch import encode_examples,pair_labels,propose,same_reference
from train_constant_planner import CORE,prepare


def integer_fraction(answer):
    try:
        return Fraction(separate(answer)[1])
    except (ValueError,ZeroDivisionError):
        return None


def panel(net,vocab,constants,core,divider,rows,spans=None):
    packed,excluded=encode_examples(rows,vocab)
    cache={}
    G,A=np.zeros(len(rows),bool),np.zeros(len(rows),bool)
    directions=np.zeros((len(rows),8),np.float32)
    truth=[integer_fraction(r["answer"]) for r in rows]
    checked=Counter(full_rows=len(rows),in_scope=len(packed))
    branch_count=0
    initial=time.perf_counter()
    for j in range(0,len(packed),32):
        part=packed[j:j+32]
        ii=[r[0] for r in part]
        g,a,ga,aa,has=propose(net,[r[1] for r in part])
        evidence=[r[2] for r in part]
        one=replay_all(g,evidence,constants,CORE,core,divider,cache=cache)
        two=replay_all(a,evidence,constants,CORE,core,divider,cache=cache)
        for k,i in enumerate(ii):
            g_status,g_ans=one[k]
            a_status,a_ans=two[k]
            branch_count+=int(has[k])
            checked["greedy_"+g_status]+=1
            checked["alternative_"+a_status]+=1
            G[i]=g_status=="finished" and g_ans==truth[i]
            A[i]=a_status=="finished" and a_ans==truth[i]
            if spans is not None:
                s=spans[i]
                g_ok,a_ok=same_reference(g[k],s),same_reference(a[k],s)
                checked.update(reference_greedy=int(g_ok),reference_branch=int(a_ok),
                               reference_additional=int(a_ok and not g_ok))
        directions[ii]=aa-ga
    seconds=time.perf_counter()-initial
    return G,A,directions,dict(**checked,alternative_proposed=branch_count,out_of_scope=len(excluded),
                               elapsed_seconds=seconds,per_second=len(rows)/max(seconds,1e-6))


def fit(g,a,d,mode):
    decisive=g^a
    win=int((a&~g).sum())
    loss=int((g&~a).sum())
    if min(win,loss)<30:
        return None,dict(available=False,branch_only=win,greedy_only=loss)
    data=d[decisive]
    if mode=="confidence":
        data=data[:,:1]
    norm=np.maximum(data.std(0),.01)
    x=torch.from_numpy(data/norm)
    y=torch.from_numpy(a[decisive].astype(np.float32))
    model=nn.Linear(x.shape[1],1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.03,weight_decay=.05)
    for _ in range(220):
        opt.zero_grad()
        z=nn.functional.binary_cross_entropy_with_logits(model(x).flatten(),y)
        z.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        w=model.weight[0].numpy().copy()
        b=float(model.bias[0])
    return lambda X:(X[:,:len(w)]/norm)@w+b,dict(
        available=True,normalizer=norm.tolist(),weight=w.tolist(),bias=b,branch_only=win,greedy_only=loss)


def selections(g,a,d,models,paired=False):
    candidates=dict(greedy=g,always_alternative=a,union_offline_only=g|a)
    for name,f in models.items():
        if f is not None:
            branch=f(d)>0.4054651081081644  # p>.60, fixed before inspecting outcomes.
            candidates[name]=np.where(branch,a,g)
    def summarize(v):
        out=dict(correct=int(v.sum()),gained=int((v&~g).sum()),lost=int((g&~v).sum()))
        if paired:
            out["both_correct"]=int((v[::2]&v[1::2]).sum())
        return out
    return {k:summarize(x) for k,x in candidates.items()}


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start,cpu=time.perf_counter(),time.process_time()
    net,vocab,cfg=load_checkpoint(args.weights)
    if cfg["triplets"]!="reconciled" or cfg.get("support_route"):
        raise ValueError("requires the baseline reconciled planner")
    constants=[Fraction(x) for x in cfg["constants"]]
    data=read(args.gsm,"train")
    words,coeffs,panels,ids=prepare(args.gsm,include_source_ids=True)
    assert words==vocab and list(coeffs)==constants
    use=panels["enhanced"]
    source_ids=ids["enhanced"]
    rng=np.random.default_rng(337823)
    positions=rng.permutation(len(source_ids["train"]))[:args.train_rows].tolist()
    train=[data[source_ids["train"][i]] for i in positions]
    tx=[use["train"][i][2] for i in positions]
    eligible=source_ids["held"]
    hold=[data[i] for i in eligible]
    hx=[r[2] for r in use["held"]]
    assert not set(eligible)&{source_ids["train"][i] for i in positions}
    core=arithmetic(args.arithmetic)
    division=Ranker()
    with np.load(args.division,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        if m["base_sha256"]!=sha256(args.arithmetic.read_bytes()).hexdigest():
            raise ValueError("changed arithmetic")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    print("scoring official training examples",file=sys.stderr,flush=True)
    g,a,d,t=panel(net,vocab,constants,core,division,train,tx)
    k,p=fit(g,a,d,"confidence")
    j,q=fit(g,a,d,"learned")
    models={"confidence_calibrated":k,"learned_choice":j}
    res={"train":dict(metrics=t,**pair_labels(g,a),confidence=p,learned=q)}
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}')
           for r in source(args.svamp)]
    asdiv,filters=verified_rows(args.asdiv,args.gsm)
    for name,rows,spans,paired in (
      ("held_train_structures",hold,hx,False),("gsm_test",read(args.gsm,"test"),None,False),
      ("svamp",svamp,None,False),("asdiv",asdiv,None,False),("goal_pairs",goal_pairs(),None,True)):
        print("scoring",name,file=sys.stderr,flush=True)
        g,a,d,stats=panel(net,vocab,constants,core,division,rows,spans)
        res[name]=dict(metrics=stats,**pair_labels(g,a),selection=selections(g,a,d,models,paired))
    return dict(weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),seed=cfg["seed"],
                train_seed=337823,train_index_sha256=sha256(json.dumps(
                    [source_ids["train"][i] for i in positions],separators=(",",":")).encode()).hexdigest(),
                held_index_sha256=sha256(json.dumps(eligible,separators=(",",":")).encode()).hexdigest(),
                asdiv_filters=filters,results=res,elapsed_seconds=time.perf_counter()-start,
                cpu_seconds=time.process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--asdiv",type=Path,required=True)
    p.add_argument("weights",type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--train-rows",type=int,default=1800)
    a=p.parse_args()
    if not 100<=a.train_rows<=3000 or not 1<=a.threads<=4:
        p.error("local branch experiment budget")
    print(json.dumps(run(a),indent=2))
