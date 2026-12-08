"""Measure where a single alternative can help, then fit a budgeted selector."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter,process_time
from statistics import median

import numpy as np
import torch
from torch import nn

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint,goal_pairs
from audit_neural_first_branch import integer_fraction
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import CORE,encode_examples,same_reference
from step_branch_proposals import propose_at_steps
from train_constant_planner import batch,prepare


def extract(net,v,constants,core,div,rows,ref=None):
    prepared,excluded=encode_examples(rows,v)
    n=len(rows)
    g=np.zeros(n,bool)
    a=np.zeros((n,3),bool)
    ok=a.copy()
    y=np.zeros((n,3,17),np.float32)
    z=np.zeros((n,3,9),np.float32)
    admitted=[0,0,0]
    gains=[0,0,0]
    reference_g=0
    cache={}
    expected=[integer_fraction(r["answer"]) for r in rows]
    for j in range(0,len(prepared),32):
        group=prepared[j:j+32]
        ids=[r[0] for r in group]
        base,f,variants=propose_at_steps(net,[r[1] for r in group])
        quantities=[r[2] for r in group]
        def convert(progs):
            r=replay_all(progs,quantities,constants,CORE,core,div,cache=cache)
            return [tag=="finished" and q==expected[i] for (tag,q),i in zip(r,ids,strict=True)]
        truth=convert(base)
        g[ids]=truth
        if ref is not None:
            ref_ok=[same_reference(p,ref[i]) for p,i in zip(base,ids,strict=True)]
            reference_g+=sum(ref_ok)
        for k,(program,features,path_features,valid) in variants.items():
            y[ids,k]=path_features
            z[ids,k,:8]=features-f
            z[ids,k,8]=k/2.
            ok[ids,k]=valid
            a[ids,k]=convert(program)
            admitted[k]+=int(valid.sum())
            if ref is not None:
                gains[k]+=sum(bool(v)and not good and same_reference(p,ref[i])
                              for v,good,p,i in zip(valid,ref_ok,program,ids,strict=True))
    return dict(base=g,alt=a,valid=ok,rank=y,delta=z,admitted=admitted,
                empty=len(excluded),reference_g=reference_g,reference_new=gains)


def fit_once(x,y,weight=1.):
    if min(int(y.sum()),int((~y).sum()))<30:
        return None
    mean=x.mean(0)
    std=x.std(0).clip(.01)
    t=torch.from_numpy((x-mean)/std)
    target=torch.from_numpy(y.astype(np.float32))
    model=nn.Linear(x.shape[1],1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.035,weight_decay=.06)
    pw=torch.tensor(weight,dtype=torch.float32)
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(t).flatten(),target,pos_weight=pw)
        loss.backward()
        opt.step()
    return mean,std,model.weight.detach().numpy().ravel().copy(),float(model.bias.detach().item())


def apply(model,x):
    mu,sd,w,b=model
    return ((x-mu)/sd)@w+b


def route_candidates(rank,valid,budget):
    scores=np.where(valid,rank,-np.inf)
    best=scores.argmax(1)
    values=scores[np.arange(len(scores)),best]
    # This is panel-budget matching without answers, not a threshold fit on test.
    idx=np.flatnonzero(np.isfinite(values))
    order=idx[np.argsort(-values[idx],kind="stable")][:budget]
    route=np.full(len(rank),-1,dtype=np.int64)
    route[order]=best[order]
    return route


def compare(x,gate,chooser,pairs):
    g,a,m,v=(x[k] for k in ("base","alt","rank","valid"))
    scores=apply(gate,m)
    budget=len(g)//4
    first=v.copy()
    first[:,1:]=False
    fixed=route_candidates(scores,first,budget)
    dynamic=route_candidates(scores,v,budget)
    choice_logit=apply(chooser,x["delta"])
    positives=a&~g[:,None]&v
    one=positives[:,0]
    later=positives[:,1:].any(1)
    def use(route):
        proposed=route>=0
        r=np.maximum(route,0)
        i=np.arange(len(g))
        switches=proposed&(choice_logit[i,r]>.4054651081081644)
        answer=np.where(switches,a[i,r],g)
        return dict(correct=int(answer.sum()),gained=int((answer&~g).sum()),lost=int((g&~answer).sum()),
                    evaluated=int(proposed.sum()),accepted=int(switches.sum()),
                    steps=np.bincount(route[proposed],minlength=3).tolist(),
                    paired=int((answer[::2]&answer[1::2]).sum()) if pairs else None)
    out=dict(rows=len(g),excluded=x["empty"],baseline=int(g.sum()),
             baseline_pairs=int((g[::2]&g[1::2]).sum()) if pairs else None,
             availability=x["admitted"],new_answers=positives.sum(0).tolist(),
             first_only_oracle=int((g|one).sum()),
             any_oracle=int((g|one|later).sum()),additional_later_unique=int((later&~one).sum()),
             complete_reference_base=x["reference_g"],complete_reference_new=x["reference_new"],
             same_budget_first=use(fixed),same_budget_dynamic=use(dynamic))
    return out


def timing(net,rows,vocab,model,chooser):
    torch.set_num_threads(1)
    items,_=encode_examples(rows[:130],vocab)
    items=[x[1] for x in items[:128]]
    checks=[]
    out={"greedy":[],"first":[],"dynamic":[]}
    with torch.inference_mode():
        for mode in out:
            for _ in range(5):
                start=perf_counter()
                used=0
                for j in range(0,len(items),32):
                    p=items[j:j+32]
                    if mode=="greedy":
                        t,i,v,*_=batch(p,np.arange(len(p)))
                        net(t,i,v,LIMIT)
                    else:
                        which=(0,) if mode=="first" else (0,1,2)
                        def route(x):
                            rank=np.zeros((len(p),3),np.float32)
                            valid=np.zeros_like(rank,dtype=bool)
                            for k,(yes,f) in x.items():
                                rank[:,k]=apply(model,f)
                                valid[:,k]=yes
                            return route_candidates(rank,valid,len(p)//4)
                        g,fg,alt=propose_at_steps(net,p,which,route=route)
                        per_row=np.stack([q[-1] for q in alt.values()]).sum(0)
                        if np.any(per_row>1):
                            raise ValueError("branch budget exceeded")
                        used+=int(per_row.sum())
                        for k,(_,f,_,yes) in alt.items():
                            # Time the same trained scoring rule used in the audit.
                            delta=np.column_stack((f-fg,np.full(len(p),k/2.,np.float32)))
                            _=apply(chooser,delta)>.4054651081081644
                out[mode].append((perf_counter()-start)*1000/len(items))
                checks.append([mode,used])
    return dict(ms_per_example={k:median(s) for k,s in out.items()},raw=out,proposal_counts=checks,
                examples=len(items),torch_threads=1)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start,cs=perf_counter(),process_time()
    net,v,cfg=load_checkpoint(a.weights)
    words,c,panels,indices=prepare(a.gsm,include_source_ids=True)
    if v!=words or cfg["triplets"]!="reconciled" or cfg.get("operand_kind"):
        raise ValueError("wrong baseline")
    source_rows=read(a.gsm,"train")
    subset=np.random.default_rng(81336).permutation(len(indices["enhanced"]["train"]))[:1600].tolist()
    idx=[indices["enhanced"]["train"][i] for i in subset]
    held=indices["enhanced"]["held"]
    if set(idx)&set(held):
        raise ValueError("training and held collide")
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as w:
        meta=json.loads(str(w["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic mismatch")
        div.load_state_dict({"score.weight":torch.from_numpy(w["score.weight"].copy())})
    print("extract official train",file=sys.stderr,flush=True)
    x=extract(net,v,c,core,div,[source_rows[i] for i in idx],
              [panels["enhanced"]["train"][i][2] for i in subset])
    vld=x["valid"]
    positives=x["alt"]&~x["base"][:,None]
    classifier=fit_once(x["rank"][vld],positives[vld],weight=7.)
    decisive=(x["alt"]^x["base"][:,None])&vld
    chooser=fit_once(x["delta"][decisive],x["alt"][decisive])
    if classifier is None or chooser is None:
        return dict(insufficient=True,new_by_step=(positives&vld).sum(0).tolist())
    config=dict(seed=cfg["seed"],base_sha256=sha256(a.weights.read_bytes()).hexdigest(),
         train_ids=sha256(json.dumps(idx,separators=(",",":")).encode()).hexdigest(),
         held_ids=sha256(json.dumps(held,separators=(",",":")).encode()).hexdigest())
    b=dict(config=config,train=compare(x,classifier,chooser,False))
    gsm=read(a.gsm,"test")
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    asdiv,_=verified_rows(a.asdiv,a.gsm)
    for name,rows,ref in (
      ("held",[source_rows[i] for i in held],[p[2] for p in panels["enhanced"]["held"]]),
      ("gsm",gsm,None),("svamp",svamp,None),("asdiv",asdiv,None),("pairs",goal_pairs(),None)):
        print("evaluate",name,file=sys.stderr,flush=True)
        p=extract(net,v,c,core,div,rows,ref)
        b[name]=compare(p,classifier,chooser,name=="pairs")
    b["timing"]=timing(net,gsm,v,classifier,chooser)
    mat={}
    for prefix,p in (("gate",classifier),("selector",chooser)):
        for name,w in zip(("mean","std","weight","bias"),p,strict=True):
            mat[f"{prefix}.{name}"]=np.asarray(w,dtype=np.float32)
    with a.out.open("xb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(config,sort_keys=True)),**mat)
    return dict(**b,weights_sha256=sha256(a.out.read_bytes()).hexdigest(),wall_seconds=perf_counter()-start,
                cpu_seconds=process_time()-cs,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("gsm","svamp","asdiv","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("weights",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=3)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))
