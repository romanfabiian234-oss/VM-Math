"""Train answer-level confidence without changing or selecting any answer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_aggregate_width import Deny
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_quantity_role import load
from audit_question_sensitivity import source
from learned_gsm_baseline import read
from train_constant_planner import CORE,prepare
from train_numeric_register_feedback import load_arithmetic


FEATURES=("depth","quantities","length","mean_operation_gap","weak_operation_gap",
          "mean_left_gap","mean_right_gap","stop_gap","reuse","repeated_inputs","mean_log_op_probability")


def _gap(scores):
    p=scores.topk(2,dim=-1).values
    return (p[...,0]-p[...,1]).clamp(0,24)


def features(pred,programs,tok,used):
    z,l,r=pred
    og,lg,rg=map(_gap,(z,l,r))
    prob=z.log_softmax(-1)
    x=[]
    for i,path in enumerate(programs):
        n=next((j for j,step in enumerate(path) if step[0]==4),len(path))
        j=max(1,n)
        valid=path[:n]
        use=[k for o,a,b in valid for k in (a,b)]
        last=n if n<len(path) else len(path)-1
        stop=(z[i,last,4]-z[i,last,:4].amax()).clamp(-24,24)
        row=[n,int(used[i].sum()),int(tok[i].ne(0).sum()),float(og[i,:j].mean()),float(og[i,:j].min()),
             float(lg[i,:j].mean()),float(rg[i,:j].mean()),float(stop),
             sum(k>=CORE for k in use)/(2*j),1-len(set(use))/(2*j),
             float(prob[i,:j].amax(-1).mean())]
        x.append(row)
    s=np.asarray(x,dtype=np.float64)
    if not np.isfinite(s).all():raise ValueError("nonfinite confidence features")
    return s


def rows_from(model,path,loaded,arith,data):
    stores={}
    def obs(indices,z,traces,x,used):
        values=features(z,traces,x,used)
        for i,q in zip(indices,values,strict=True):
            if i in stores:raise ValueError("duplicate evaluated row")
            stores[i]=q
    e=evaluate(path,data,*arith,loaded=loaded,offline=False,with_indices=True,
               batch_observer=obs,with_finished_indices=True,batch_size=64)
    finished=e["finished_indices"]["neural"];correct=set(e["verified_indices"]["neural"])
    outer=e["counters"]["neural"]
    if not correct.issubset(finished) or len(finished)!=outer.get("finished",0) or not set(finished)<=stores.keys():
        raise ValueError("unmatched scoring paths")
    x=np.asarray([stores[i] for i in finished],dtype=np.float64).reshape(-1,len(FEATURES))
    y=np.asarray([i in correct for i in finished],dtype=bool)
    return x,y,finished,outer


def fit(x,y):
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-6)
    z=torch.from_numpy((x-mean)/scale)
    target=torch.from_numpy(y).double()
    w=torch.zeros(z.shape[1],dtype=torch.float64,requires_grad=True)
    b=torch.zeros((),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w,b],lr=1.,max_iter=80,line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(set_to_none=True)
        p=F.binary_cross_entropy_with_logits(z@w+b,target)+.02*w.square().mean()
        p.backward()
        return p
    opt.step(f)
    return mean,scale,w.detach().numpy(),float(b.detach())


def stats(mask,y,ids,n):
    kept=np.asarray(mask,dtype=bool)
    c=int((kept&y).sum());w=int((kept&~y).sum())
    return dict(accepted=int(kept.sum()),kept_correct=c,kept_wrong=w,removed_correct=int(y.sum())-c,
                removed_wrong=int((~y).sum())-w,finished=len(y),questions=n,indices=[i for i,b in zip(ids,kept,strict=True) if b])


def top(scores,ids,k,reverse_ties=False):
    q=sorted(range(len(scores)),key=lambda i:(-scores[i],-ids[i] if reverse_ties else ids[i]))[:k]
    x=np.zeros(len(scores),dtype=bool);x[q]=True
    return x


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start,cpu=perf_counter(),process_time()
    v,_,d,ids=prepare(a.gsm,include_source_ids=True)
    raw=read(a.gsm,"train")
    select=sorted(ids["enhanced"]["train"],key=lambda j:sha256(f"confidence-only-pilot-scope:{j}".encode()).digest())[:768]
    pin=sha256(json.dumps(select,separators=(",",":")).encode()).hexdigest()
    if pin!="b19806a65dbeb665e27622a7bd99c66b71365bd8aeb2b89c12443ee6b48960ab" or set(select)&set(ids["enhanced"]["held"]):
        raise ValueError("fixed preflight set not reproduced")
    net,w,c=load_checkpoint(a.base)
    if v!=w or c.get("triplets")!="reconciled":raise ValueError("wrong initial domain")
    math=load_arithmetic(a.arithmetic,a.division)
    params=(net,w,c)
    x,y,ii,fitc=rows_from(net,a.base,params,math,[raw[i] for i in select])
    if y.sum()<30 or (~y).sum()<30:raise ValueError("not enough mixed outcomes to fit")
    reused=None
    if a.reuse is None:
        mean,scale,weight,bias=fit(x,y)
    else:
        with np.load(a.reuse,allow_pickle=False) as z:
            reused=json.loads(str(z["metadata"]))
            if (reused["train_ids_sha256"]!=pin or reused["base_sha256"]!=sha256(a.base.read_bytes()).hexdigest()
                    or reused["features"]!=list(FEATURES) or reused["seed"]!=c["seed"]):
                raise ValueError("calibrator pairing or feature mismatch")
            mean,scale,weight=(z[k].copy() for k in ("mean","scale","weight"))
            bias=float(z["bias"])
            if any(u.shape!=(len(FEATURES),) or not np.isfinite(u).all() for u in (mean,scale,weight)) or (scale<=0).any() or not np.isfinite(bias):
                raise ValueError("invalid calibration parameters")
    def score(z):return ((z-mean)/scale)@weight+bias
    fitm=score(x)
    cutoff=float(np.median(fitm))
    if reused is not None and cutoff!=reused["cutoff"]:raise ValueError("fundamental threshold moved on replay")
    svamp=[dict(question=i["Body"]+" "+i["Question"],answer=f'#### {i["Answer"]}') for i in source(a.svamp)]
    av,ainfo=verified_rows(a.asdiv,a.gsm)
    role=load(Path("data/role-grounding-pairs.json"),Deny(()))[0]
    extra=load(Path("data/lexical-edge-blind-role.json"),Deny(()),pin="2c955303259a1d237a736c3cab2ee27b0967ba252bd6214d98dd37badba325a4",pairs=12)[0]
    datasets=dict(gsm=read(a.gsm,"test"),held=[raw[i] for i in ids["enhanced"]["held"]],svamp=svamp,asdiv=av,
                  roles=role,wording=extra)
    out={}
    for name,panel in datasets.items():
        x,y,ii,base=rows_from(net,a.base,params,math,panel)
        q=score(x);k=len(ii)//2
        learned=stats(top(q,ii,k),y,ii,len(panel))
        control=stats(top(x[:,3],ii,k),y,ii,len(panel))
        fixed=stats(q>=cutoff,y,ii,len(panel))
        robustness={}
        for fraction in (0.25,0.5,0.75):
            n=int(len(ii)*fraction)
            m=top(q,ii,n); c0=top(x[:,3],ii,n)
            m1=top(q,ii,n,True);c1=top(x[:,3],ii,n,True)
            robustness[str(fraction)]=dict(coverage_count=n,learned_correct=int((m&y).sum()),
                baseline_correct=int((c0&y).sum()),reverse_learned_correct=int((m1&y).sum()),
                reverse_baseline_correct=int((c1&y).sum()),swapped_learned=int(np.logical_xor(m,m1).sum()),
                swapped_baseline=int(np.logical_xor(c0,c1).sum()))
        out[name]=dict(base=base,half_learned=learned,half_operation_gap=control,train_cutoff=fixed,robustness=robustness,
                        actual_half_difference=learned["kept_correct"]-control["kept_correct"])
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(seed=c["seed"],cutoff=cutoff,features=FEATURES,train_ids_sha256=pin,
             base_sha256=sha256(a.base.read_bytes()).hexdigest(),config="confidence_only_LBFGS_L2_.02")
    path=a.out/"weights.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            mean=mean,scale=scale,weight=weight,bias=np.asarray(bias))
    path.with_suffix(".tmp").replace(path)
    z=dict(config=cfg,training=dict(finished=len(fitm),correct=fitc.get("correct",0),counts=fitc),
           benchmarks=out,reused_scores=a.reuse is not None,asdiv_scope=ainfo,weights_sha256=sha256(path.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
    t=a.out/"result.tmp";t.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");t.replace(a.out/"result.json")
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("gsm","base","svamp","asdiv","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--reuse",type=Path)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
