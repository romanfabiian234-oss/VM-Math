"""Read-only ranker + small learned evidence gate; separate calibration and generated dev."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn

from learned_arithmetic_chain import save
from train_neural_event_word_alignment import (
    aligned_encode,load_linker,score_row,
)
from train_value_support_verifier import atom
from vm_neural_event_edge_training_data import DEV_NAMES,TIMES,TRAIN_NAMES,development_rows,training_rows


def rename(row,salt):
    """Identity-preserving OOV variants; no change to edge IDs or labels."""
    n=tuple(DEV_NAMES)+tuple(TRAIN_NAMES)+tuple(TIMES)
    d={x:"Qel"+("av","om","iru","thon")[i%4]+chr(65+i%26)+chr(97+(i//26+salt)%26)
       for i,x in enumerate(n)}
    rg=re.compile(r"\b(?:"+"|".join(map(re.escape,n))+r")\b")
    txt=row["story"]; ed=[(m.end(),len(d[m[0]])-len(m[0])) for m in rg.finditer(txt)]
    def shift(i):
        return i+sum(delta for end,delta in ed if end<=i)
    def spans(xs):
        return [dict(x,start=shift(x["start"]),end=shift(x["end"])) for x in xs]
    return dict(row,story=rg.sub(lambda m:d[m[0]],txt),query=rg.sub(lambda m:d[m[0]],row["query"]),
                events=spans(row["events"]),quantities=spans(row["quantities"]))


@torch.inference_mode()
def summarize(model,rows,spelling):
    out=[]
    for r in rows:
        raw=rename(r,6 if spelling else 2) if spelling else r
        safe={k:raw[k] for k in ("story","query","events","quantities")}
        z=aligned_encode(safe,"aligned");a=score_row(model,safe,"aligned")
        edge_values=np.asarray([x["score"] for x in a["scores"]],dtype=np.float32)
        order=np.argsort(-edge_values,kind="stable")
        j,l=map(int,order[:2])
        best=float(edge_values[j]);runner=float(edge_values[l]);none=a["none_score"]
        wf=z["word_features"];top=wf[j]; runner_w=wf[l]
        # Shared anchor footprint across candidates; no specific name/class inputs.
        anchor=(wf[:,:,0].mean(0)<.6)&(wf[:,:,0].max(0)>0)
        rare=top[anchor,:].mean(0) if anchor.any() else np.zeros(4,dtype=np.float32)
        diff=top.mean(0)-runner_w.mean(0)
        f=np.asarray([best, best-runner, float(best-edge_values.mean()), float(edge_values.std()),
                      float(anchor.mean()) if len(anchor) else 0,*top.mean(0),*rare,*diff,
                      *z["word_geometry"][j]],dtype=np.float32)
        pred=list(z["edge_ids"][j]); y=r["gold_edge"]
        out.append(dict(features=f,margin=best-none,accepted=a["prediction"] is not None,
                        perfect=pred==y,supported=y is not None,pair=r["pair"],
                        family=r["family"],id=r["id"]))
    return out


def metrics(rows,acceptance):
    o=Counter(); parents={}
    for r,accept in zip(rows,acceptance,strict=True):
        relevant=(r["perfect"] and accept) if r["supported"] else not accept
        o.update(rows=1,supported=int(r["supported"]),forced_correct=int(r["perfect"]),
                 exact_supported=int(r["supported"] and relevant), false_accept=int(not r["supported"] and accept),
                 wrong_supported=int(r["supported"] and accept and not relevant),
                 false_refuse=int(r["supported"] and not accept))
        parents.setdefault(r["pair"],[]).append(relevant)
    o["full_source_trios"]=sum(len(xs)==3 and all(xs) for xs in parents.values())
    return dict(o)


def learned(model,rows,mean,std):
    f=np.stack([x["features"] for x in rows])
    with torch.inference_mode():
        return model(torch.from_numpy((f-mean)/std)).flatten().numpy()


def tune(values,rows):
    # Independent calibration; fixed condition rather than target-tuned dev threshold.
    vals=np.asarray(values,dtype=np.float64)
    ordered=np.unique(vals)
    between=(ordered[1:]+ordered[:-1])/2
    candidates=np.r_[np.nextafter(ordered[0],-np.inf),between,np.nextafter(ordered[-1],np.inf)]
    best=None
    for t in candidates:
        z=metrics(rows,vals>=t)
        rank=(z["false_accept"]<=2 and z["wrong_supported"]<=4,z["exact_supported"],
              -z["false_accept"],-z["wrong_supported"],float(t))
        if rank[0] and (best is None or rank>best[0]):
            best=(rank,float(t),z)
    if best is None:
        raise ValueError("calibration must include refusing all")
    return best[1],best[2]


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    begin,cpu=perf_counter(),process_time()
    scorer,meta=load_linker(a.weights)
    if meta["seed"]!=a.seed or meta["arm"]!="aligned":
        raise ValueError("gate must use matching frozen aligned ranker")
    model_digest=sha256(a.weights.read_bytes()).hexdigest()
    base=training_rows(9000+a.seed,128)
    # Grouped independent training/calibration; no held author panel loaded.
    tr=base[:288];cal=base[288:]
    names={r["pair"] for r in tr}
    if names&{r["pair"] for r in cal}:
        raise RuntimeError("calibration shares parents")
    test=development_rows(700+a.seed,24)
    assert not names&{r["pair"] for r in test}
    digest=lambda r:sha256(json.dumps(r,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    inputs=dict(train_sha256=digest(tr),cal_sha256=digest(cal),dev_sha256=digest(test),ranker_sha256=model_digest)
    train=[*summarize(scorer,tr,False),*summarize(scorer,tr,True)]
    calibration=[*summarize(scorer,cal,False),*summarize(scorer,cal,True)]
    if a.no_raw_logits:
        for z in (*train,*calibration):
            z["features"]=z["features"][4:]
    matrix=np.stack([x["features"] for x in train]);mean=matrix.mean(0);std=matrix.std(0).clip(.01)
    x=torch.from_numpy((matrix-mean)/std)
    y=torch.asarray([v["perfect"] for v in train],dtype=torch.float32)
    torch.manual_seed(a.seed)
    gate=nn.Sequential(nn.Linear(x.shape[-1],16),nn.Tanh(),nn.Linear(16,1))
    opt=torch.optim.AdamW(gate.parameters(),lr=.01,weight_decay=.01)
    hist=[]
    for step in range(1,181):
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,41021]))
        ids=torch.from_numpy(rng.integers(len(y),size=32))
        loss=nn.functional.binary_cross_entropy_with_logits(gate(x[ids]).flatten(),y[ids])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%30==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt";w=a.out/"weights.npz"
    if checkpoint.exists() or w.exists():raise FileExistsError(checkpoint)
    cfg=dict(seed=a.seed,steps=180,fit_source=inputs,feature_count=x.shape[-1],
             parameters=sum(p.numel() for p in gate.parameters()),layers=[x.shape[-1],16,1],
             features="structure_only" if a.no_raw_logits else "structure_and_rank_logits",
             code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    save(checkpoint,dict(step=180,contract=cfg,history=hist,model=gate.state_dict(),optimizer=opt.state_dict(),
                         feature_mean=torch.from_numpy(mean),feature_std=torch.from_numpy(std)))
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),mean=mean,std=std,
                            **{k:v.detach().numpy() for k,v in gate.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    mv=np.asarray([r["margin"] for r in calibration])
    thresholds={}; cal_metrics={}
    for name,v in (("calibrated_margin",mv),("learned_gate",learned(gate,calibration,mean,std))):
        thresholds[name],cal_metrics[name]=tune(v,calibration)
    cases={}
    for key,renamed in (("ordinary",False),("renamed",True)):
        rows=summarize(scorer,test,renamed)
        if a.no_raw_logits:
            for z in rows:z["features"]=z["features"][4:]
        caps={"native":[r["accepted"] for r in rows],
              "calibrated_margin":np.asarray([r["margin"] for r in rows])>=thresholds["calibrated_margin"],
              "learned_gate":learned(gate,rows,mean,std).astype(np.float64)>=thresholds["learned_gate"]}
        cases[key]={k:metrics(rows,v) for k,v in caps.items()}
    comparison={}
    for key,rs in cases.items():
        best=max(rs[k]["exact_supported"] for k in ("native","calibrated_margin"))
        risk=min(rs[k]["false_accept"]+rs[k]["wrong_supported"] for k in ("native","calibrated_margin"))
        a0=rs["learned_gate"]
        comparison[key]=dict(gain=a0["exact_supported"]-best,
                             risk_delta=a0["false_accept"]+a0["wrong_supported"]-risk)
    qualified=(comparison["ordinary"]["gain"]>=0 and comparison["renamed"]["gain"]>=4
               and all(x["risk_delta"]<=0 for x in comparison.values()))
    atom(a.out/"result.json",dict(config=cfg,results=cases,comparison=comparison,gate=qualified,
      weights_sha256=sha256(w.read_bytes()).hexdigest(),checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
      calibration=cal_metrics,thresholds=thresholds,history=hist,cpu_seconds=process_time()-cpu,
      wall_seconds=perf_counter()-begin))
    print(json.dumps(dict(results=cases,gate=qualified)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","out"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--seed",required=True,choices=(37,83),type=int)
    p.add_argument("--no-raw-logits",action="store_true")
    p.add_argument("--threads",default=1,choices=(1,),type=int)
    run(p.parse_args())
