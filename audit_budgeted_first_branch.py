"""Hold branch use to two predeclared budgets and test unchanged selections."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch import nn

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import goal_pairs,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_neural_first_branch import integer_fraction
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from branch_fast_features import measured_proposals
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import CORE,encode_examples,propose
from train_constant_planner import batch,prepare


@torch.no_grad()
def extract(net,c,rows,v,core,division):
    prep,excluded=encode_examples(rows,v)
    n=len(rows)
    g,a=np.zeros(n,bool),np.zeros(n,bool)
    m=np.zeros((n,8),np.float32)
    x=np.zeros((n,12),np.float32)
    available=np.zeros(n,bool)
    cache={}
    values=[integer_fraction(r["answer"]) for r in rows]
    for j in range(0,len(prep),32):
        part=prep[j:j+32]
        pos=[r[0] for r in part]
        first,second,fa,fb,gate,has=measured_proposals(net,[r[1] for r in part])
        evidence=[r[2] for r in part]
        for kind,prog in enumerate((first,second)):
            outcomes=replay_all(prog,evidence,c,CORE,core,division,cache=cache)
            for (tag,y),i in zip(outcomes,pos,strict=True):
                (g if kind==0 else a)[i]=(tag=="finished" and y==values[i])
        x[pos]=gate
        m[pos]=fb-fa
        available[pos]=has
    return g,a,m,x,available


def fit_gate(g,a,x,available):
    x=x[available]
    y=(a&~g)[available]
    if int(y.sum())<30:
        raise ValueError("too few training opportunities for the gate")
    scale=x.std(0).clip(.01)
    mean=x.mean(0)
    z=torch.from_numpy((x-mean)/scale)
    target=torch.from_numpy(y.astype(np.float32))
    model=nn.Linear(x.shape[1],1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt=torch.optim.AdamW(model.parameters(),lr=.035,weight_decay=.05)
    weight=torch.tensor(min(8.,float((~y).sum())/int(y.sum())))
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(z).flatten(),target,pos_weight=weight)
        loss.backward()
        opt.step()
    w=model.weight.detach()[0].numpy().copy()
    b=float(model.bias.detach()[0])
    a=((x-mean)/scale)@w+b
    thresholds={str(p):float(np.quantile(a,1-p/100.)) for p in (25,50)}
    return mean,scale,w,b,thresholds


def select(g,a,difference,first,available,gate,selector,pairs):
    center,scale,w,b,thresholds=gate
    z=((first-center)/scale)@w+b
    norm,weights,bias=selector
    selected=((difference/norm)@weights+bias)>0.4054651081081644
    def one(visit):
        changed=selected&visit
        answer=np.where(changed,a,g)
        return dict(correct=int(answer.sum()),new=int((answer&~g).sum()),lost=int((g&~answer).sum()),
                    proposals=int(visit.sum()),switches=int(changed.sum()),
                    solved_pairs=int((answer[::2]&answer[1::2]).sum()) if pairs else None)
    return {"greedy":one(np.zeros_like(available)), "all":one(available),
            **{name:one(available&(z>=t)) for name,t in thresholds.items()}}


def speed(net,rows,gate):
    torch.set_num_threads(1)
    center,scale,w,b,thresholds=gate
    f=lambda x,budget:((x-center)/scale)@w+b>=thresholds[budget]
    def one(mode):
        tick=time.perf_counter()
        count=0
        for i in range(0,len(rows),32):
            part=rows[i:i+32]
            if mode=="greedy":
                tok,p,m,*_=batch(part,np.arange(len(part)))
                net(tok,p,m,LIMIT)
            elif mode=="legacy":
                z=propose(net,part)
                count+=sum(z[-1])
            else:
                z=measured_proposals(net,part,gate=None if mode=="all" else lambda x:f(x,mode))
                count+=int(z[-1].sum())
        return (time.perf_counter()-tick)*1000/len(rows),count
    modes=["greedy","legacy","all","25","50"]
    out={k:[] for k in modes}
    with torch.inference_mode():
        for mode in modes:
            one(mode)
        for rotate in range(5):
            for mode in modes[rotate:]+modes[:rotate]:
                out[mode].append(one(mode))
    return {k:dict(ms_median=median(t[0] for t in v),seconds_raw=[t[0]/1000*len(rows) for t in v],
                   proposed=v[0][1],examples=len(rows)) for k,v in out.items()}


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    begin=time.perf_counter()
    net,vocab,cfg=load_checkpoint(a.weights)
    base_sha=sha256(a.weights.read_bytes()).hexdigest()
    with np.load(a.selector,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=base_sha or meta["seed"]!=cfg["seed"]:
            raise ValueError("unmatched learned chooser")
        selector=tuple(z["learned."+k].copy() for k in ("normalizer","weight","bias"))
    v,constants,panels,indices=prepare(a.gsm,include_source_ids=True)
    assert v==vocab
    src=indices["enhanced"]["train"]
    p=np.random.default_rng(337823).permutation(len(src))[:1800].tolist()
    official=read(a.gsm,"train")
    fit=[official[src[i]] for i in p]
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        config=json.loads(str(z["metadata"]))
        if config["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic mismatch")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    g,u,d,x,vv=extract(net,constants,fit,v,core,division)
    gate=fit_gate(g,u,x,vv)
    official_test=read(a.gsm,"test")
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    asdiv,_=verified_rows(a.asdiv,a.gsm)
    other=goal_pairs()
    groups={}
    for name,rows in (("gsm_test",official_test),("svamp",svamp),("asdiv",asdiv),("goal_pairs",other)):
        a1,b1,c1,d1,e1=extract(net,constants,rows,v,core,division)
        groups[name]=dict(rows=len(rows),modes=select(a1,b1,c1,d1,e1,gate,selector,name=="goal_pairs"))
    samples,_=encode_examples(official_test[:140],v)
    timed=speed(net,[p[1] for p in samples[:128]],gate)
    ctr,scale,w,b,thresholds=gate
    meta=dict(base_sha256=base_sha,seed=cfg["seed"],selector_sha256=sha256(a.selector.read_bytes()).hexdigest(),
              train_ids_sha256=sha256(json.dumps([src[i] for i in p],separators=(",",":")).encode()).hexdigest(),
              thresholds=thresholds,train_branch_only=int((u&~g).sum()))
    np.savez_compressed(a.out,metadata=np.asarray(json.dumps(meta,sort_keys=True)),
                        mean=ctr,scale=scale,weight=w,bias=np.asarray(b,dtype=np.float32))
    return dict(config=meta,benchmark=timed,panels=groups,training=select(g,u,d,x,vv,gate,selector,False),
                weights_sha256=sha256(a.out.read_bytes()).hexdigest(),elapsed_seconds=time.perf_counter()-begin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--asdiv",type=Path,required=True)
    p.add_argument("--selector",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",choices=(1,2,3),type=int,default=3)
    p.add_argument("weights",type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    print(json.dumps(run(a),indent=2))
