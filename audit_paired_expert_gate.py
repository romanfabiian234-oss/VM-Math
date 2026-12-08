"""Train-only gate between original and paired-expert models; one path at inference."""
import argparse
from hashlib import blake2s,sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

import numpy as np
import torch
from torch import nn

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,goal_pairs,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_paired_context import per_family
from audit_question_sensitivity import source
from learned_division_selector import Ranker
from learned_gsm_baseline import read,tokens
from paired_pointer_corpus import load
from train_constant_planner import prepare


WIDTH=768


def features(rows):
    """Text only: normalize numerical magnitudes and hash words and word pairs."""
    out=np.zeros((len(rows),WIDTH),np.float32)
    for i,row in enumerate(rows):
        text=re.sub(r"[0-9]+(?:\.[0-9]+)?","zxqnumber",row["question"].lower())
        w=tokens(text)
        atoms=("w:"+x for x in w)
        phrases=("b:"+a+"|"+b for a,b in zip(w,w[1:]))
        def index(key):
            return int.from_bytes(blake2s(key.encode(),digest_size=4).digest(),"little")%WIDTH
        out[i,[index(z) for z in atoms]]=1.
        out[i,[index(z) for z in phrases]]=1.
    return out


def block(a,path,rows,core,division,model):
    x=evaluate(path,rows,core,division,loaded=model,arith_cache={},with_indices=True,offline=False,batch_size=80)
    return set(x["verified_indices"]["neural"]),x["counters"]["neural"]


def labels(a,shared,pool,core,division):
    parent,expert=shared
    base,_=block(a,a.base,pool,core,division,parent)
    spec,_=block(a,a.expert,pool,core,division,expert)
    return np.asarray([i in spec and i not in base for i in range(len(pool))]),base,spec


def fit(x,y):
    if min(int(y.sum()),int((~y).sum()))<30:
        raise ValueError("too few supervised training decisions")
    XT=torch.from_numpy(x)
    train=torch.from_numpy(y.astype(np.float32))
    model=nn.Linear(x.shape[1],1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.15)
    for _ in range(210):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(XT).flatten(),train)
        loss.backward()
        opt.step()
    return model.weight.detach().numpy().ravel().copy(),float(model.bias.detach().item())


def metrics(a,shared,rows,core,division,gate,threshold,pair=False):
    assigned=gate(features(rows))>threshold
    expert_idx=np.flatnonzero(assigned).tolist()
    base_idx=np.flatnonzero(~assigned).tolist()
    parent,expert=shared
    target=set()
    for w,ids,m in ((a.base,base_idx,parent),(a.expert,expert_idx,expert)):
        if ids:
            p,_=block(a,w,[rows[j] for j in ids],core,division,m)
            target.update(ids[i] for i in p)
    control,_=block(a,a.base,rows,core,division,parent)
    s=dict(rows=len(rows),routed=len(expert_idx),correct=len(target),base=len(control),
           gained=len(target-control),lost=len(control-target))
    if pair:
        pair_count=lambda x:sum(i in x and i+1 in x for i in range(0,len(rows),2))
        s.update(base_pairs=pair_count(control),routed_pairs=pair_count(target))
    return s


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start=perf_counter()
    parent=load_checkpoint(a.base)
    expert=load_checkpoint(a.expert)
    _,v,c=expert
    if parent[2]["seed"]!=c["seed"] or c.get("paired_context")!="split":
        raise ValueError("paired expert must be the independently scoped candidate")
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        if m["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetics mismatch")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    rng=Random(7181)
    official=read(a.gsm,"train")
    _,_,_,scope=prepare(a.gsm,include_source_ids=True)
    idx=rng.sample(scope["enhanced"]["train"],1800)
    group=per_family(load(a.data,v,c["constants"],"train"))
    selected={}
    for key in sorted(group):
        selected[key]=rng.sample(group[key],200)
    syn=[x[1] for k,p in selected.items() for pair in p[:150] for x in pair]
    syn_cal=[x[1] for k,p in selected.items() for pair in p[150:] for x in pair]
    normal=[official[i] for i in idx[:1400]]
    normal_cal=[official[i] for i in idx[1400:]]
    y,_,_=labels(a,(parent,expert),normal+syn,core,division)
    w,b=fit(features(normal+syn),y)
    gate=lambda x:x@w+b
    _,parent_ok,expert_ok=labels(a,(parent,expert),normal_cal,core,division)
    cal_scores=gate(features(normal_cal))
    harm=parent_ok-expert_ok
    threshold=max(.4054651081081644,max((float(cal_scores[i])+1e-5 for i in harm),default=-np.inf))
    train_cal=dict(official_rows=len(normal_cal),harm_if_route=len(harm),
                   original_synthetic_rows=len(syn_cal),
                   original_synthetic_routed=int((gate(features(syn_cal))>threshold).sum()))
    held=per_family(load(a.data,v,c["constants"],"held"))
    held_small={k:[t[1] for pair in Random(28711+j).sample(p,100) for t in pair]
                for j,(k,p) in enumerate(sorted(held.items()))}
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    asdiv,_=verified_rows(a.asdiv,a.gsm)
    allsets={"gsm":read(a.gsm,"test"),"svamp":svamp,"asdiv":asdiv,"paired_goals":goal_pairs(),**held_small}
    if a.extra is not None:
        novel=json.loads(a.extra.read_text())
        allsets.update({"novel_"+k:v for k,v in novel.items()})
    s={}
    for k,questions in allsets.items():
        s[k]=metrics(a,(parent,expert),questions,core,division,gate,threshold,pair=k not in ("gsm","svamp","asdiv"))
    config=dict(seed=c["seed"],base_sha256=sha256(a.base.read_bytes()).hexdigest(),
                expert_sha256=sha256(a.expert.read_bytes()).hexdigest(),threshold=threshold,
                seed_fit=7181,official_fit=len(normal),synthetic_fit=len(syn),positives=int(y.sum()),
                original_train_ids_sha256=sha256(json.dumps(idx,separators=(",",":")).encode()).hexdigest())
    with a.out.open("xb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(config,sort_keys=True)),
                            weight=w,bias=np.asarray(b,dtype=np.float32))
    return dict(config=config,calibration=train_cal,results=s,wall_seconds=perf_counter()-start,
                weights_sha256=sha256(a.out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","data","svamp","asdiv","base","expert","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--extra",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
