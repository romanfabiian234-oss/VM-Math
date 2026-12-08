"""Convex first-operation readout probe: train on verified GSM traces only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_aggregate_width import Deny,panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint,evaluate
from audit_neural_plan_execution import arithmetic
from audit_quantity_role import load as role_load
from audit_question_sensitivity import source
from audit_rationale_blind import data_for
from audit_stop_attribution import first_departure
from learned_arithmetic_chain import save
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import batch,prepare


def first_features(net,rows):
    fx=[];logits=[];gold=[]
    for p in range(0,len(rows),64):
        part=rows[p:p+64]
        tok,pos,m,*_=batch([(a,b,[]) for a,b,_ in part],np.arange(len(part)))
        ctx=net.planner_context(tok,pos,m)
        h=net.initial(ctx[0])
        out=net.rollout_context(ctx,m,1)[0]
        fx.append(h.detach())
        logits.append(out[:,0,:4].detach())
        gold.extend(x[0][0] for _,_,x in part)
    return torch.cat(fx).double(),torch.cat(logits).double(),torch.tensor(gold)


def correction(h,w,b):
    bias=F.linear(h,w,b)
    return bias-bias.mean(1,keepdim=True)


def predictor(net,w,b):
    def apply(x,p,m,s,_=None):
        ctx=net.planner_context(x,p,m)
        corr=correction(net.initial(ctx[0]),w,b)
        return net.rollout_context(ctx,m,s,first_operator_bias=corr)
    return apply


@torch.inference_mode()
def structural(fn,rows):
    out=Counter()
    for p in range(0,len(rows),64):
        block=rows[p:p+64]
        t,q,m,*_=batch([(a,b,[]) for a,b,_ in block],np.arange(len(block)))
        pred=pack(*fn(t,q,m,LIMIT))
        for prog,(_,_,r) in zip(pred,block,strict=True):
            d,f=first_departure(prog,r)
            out["operator"]+=prog[0][0]==r[0][0]
            out["first"]+=d>0
            out["whole"]+=f=="exact_stop"
        out["rows"]+=len(block)
    return out


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,v,base=load_checkpoint(a.base)
    vocab,_,d,ids=prepare(a.gsm,include_source_ids=True)
    if v!=vocab or base.get("triplets")!="reconciled" or set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):
        raise ValueError("invalid fixed model or split")
    fit=d["enhanced"]["train"];held=d["enhanced"]["held"]
    with torch.no_grad():h,original,y=first_features(net,fit)
    w=torch.zeros((4,h.shape[-1]),dtype=torch.float64,requires_grad=True)
    b=torch.zeros((4,),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w,b],lr=1.,max_iter=300,history_size=25,line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(set_to_none=True)
        obj=F.cross_entropy(original+correction(h,w,b),y)+.003*(w.square().mean()+b.square().mean())
        obj.backward()
        return obj
    opt.step(f)
    p=a.out;p.mkdir(parents=True,exist_ok=True)
    cfg=dict(version=1,seed=base["seed"],baseline_sha256=sha256(a.base.read_bytes()).hexdigest(),
              fit_scope_sha256=sha256(json.dumps(ids["enhanced"]["train"],separators=(",",":")).encode()).hexdigest(),
              scope="frozen first op only",float64_l2=.003)
    with (p/"projector.tmp").open("wb") as z:
        np.savez_compressed(z,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            bias=b.detach().float().numpy(),weight=w.detach().float().numpy())
    (p/"projector.tmp").replace(p/"projector.npz")
    save(p/"optimizer.pt",dict(step=1,contract=cfg,model={"weight":w.detach(),"bias":b.detach()},
                              optimizer=opt.state_dict(),history=[]))
    core=arithmetic(a.arithmetic);div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic companion")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    asdiv,af=verified_rows(a.asdiv,a.gsm)
    agg,gf,ad=panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    oldrole=role_load(Path("data/role-grounding-pairs.json"),Deny(()))[0]
    later=role_load(Path("data/lexical-edge-blind-role.json"),Deny(()),pin="2c955303259a1d237a736c3cab2ee27b0967ba252bd6214d98dd37badba325a4",pairs=12)[0]
    sets=dict(gsm=read(a.gsm,"test"),svamp=[dict(question=x["Body"]+" "+x["Question"],answer=f'#### {x["Answer"]}') for x in source(a.svamp)],
              asdiv=asdiv,aggregate=agg,role=oldrole,lexical_blind=later)
    cache={k:{} for k in sets};result={}
    for tag,fn in (("regular",lambda x,p,m,s,_=None:net(x,p,m,s)),
                   ("convex",predictor(net,w.detach().float(),b.detach().float()))):
        a1=structural(fn,held)
        rows={}
        for key,z in sets.items():
            cell=evaluate(a.base,z,core,div,offline=False,loaded=(net,vocab,base),batch_predict=fn,arith_cache=cache[key],
                          with_indices=True,batch_size=64,pairs=key in ("role","lexical_blind"))
            rows[key]=dict(rows=len(z),correct=cell["counters"]["neural"].get("correct",0),
                           counters=cell["counters"]["neural"],indices=cell["verified_indices"]["neural"])
            if key in ("role","lexical_blind"):
                rows[key]["structure"]=structural(fn,data_for(vocab,z))
        result[tag]=dict(held=a1,values=rows)
    l,r=(result[x] for x in ("regular","convex"))
    delta={k:r["values"][k]["correct"]-l["values"][k]["correct"] for k in sets}
    d=dict(config=cfg,fit_rows=len(fit),fit_original_top4=int(original.argmax(1).eq(y).sum()),
           fit_refit_top4=int((original+correction(h,w,b)).argmax(1).eq(y).sum()),
           held_ids_sha256=sha256(json.dumps(ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
           results=result,deltas=delta,aggregate_sha256=ad,aggregate_scope=gf,asdiv_scope=af,
           gate=bool(r["held"]["operator"]-l["held"]["operator"]>=10 and r["held"]["first"]>=l["held"]["first"] and
                     delta["gsm"]>=5 and delta["svamp"]>=-3 and delta["asdiv"]>=-5),
           weight_sha256=sha256((p/"projector.npz").read_bytes()).hexdigest(),wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    f=p/"result.tmp";f.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n");f.replace(p/"result.json")
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","svamp","asdiv","aggregate","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
