"""Train an optional rationale contrast without using a solver at inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_operand_lexical_grounding import pairs_for,MIN_ROWS
from learned_arithmetic_chain import save
from learned_gsm_baseline import read
from learned_operation_triplets import OperationTriplets,triplet_loss
from learned_rationale_observer import observer_loss,preceding_good
from train_constant_planner import batch,prepare

GATE=Path(__file__).resolve().parent/"experiments/rationale_observer_gate.json"
AUX=.20


def read_gate(gsm,checked_sample):
    g=json.loads(GATE.read_text())
    src=sha256((gsm/"train.jsonl").read_bytes()).hexdigest()
    actual=checked_sample.read_bytes()
    if g["source_sha256"]!=src or g["fresh_sample_sha256"]!=sha256(actual).hexdigest():
        raise ValueError("wrong independently reviewed material")
    sample={x["source_index"] for x in json.loads(actual)}
    clear,mixed,wrong=(set(g[z]) for z in ("clear_ids","mixed_ids","wrong_ids"))
    rule=g["eligibility"]
    if len(sample)!=rule["sample_size"] or len(clear)<rule["minimum_clear"] or len(wrong)>rule["maximum_wrong"] or (
        clear|mixed|wrong)!=sample or len(clear)+len(mixed)+len(wrong)!=len(sample):
        raise ValueError("independent quality gate failed")
    return sample|set(g["prior_review_ids"]),g


def corpus(gsm,vocab,packed,constants,checked_sample):
    block,g=read_gate(gsm,checked_sample)
    train_ids=packed["train"]
    texts=read(gsm,"train")
    ids={w:i for i,w in enumerate(vocab)}
    regular=[];enriched=[]
    for k,i in enumerate(train_ids):
        if i in block:
            continue
        regular.append(k)
        for r in pairs_for(texts[i],constants):
            a=[ids[w] for w in r["candidate_positive"] if w in ids]
            b=[ids[w] for w in r["candidate_decoy"] if w in ids]
            if a and b and not set(a).intersection(b):
                enriched.append((k,r["exact_step"]-1,a,b))
    if len({z[0] for z in enriched})<MIN_ROWS:
        raise ValueError("not enough distinct eligible lexical support after filtering")
    return regular,enriched,g


def sampled_step(regular,enriched,seed,step):
    r=np.random.default_rng(np.random.SeedSequence([947201,seed,step]))
    ordinary=r.integers(0,len(regular),24)
    rare=r.integers(0,len(enriched),8)
    reverse=r.integers(0,2,len(rare))
    train=[regular[i] for i in ordinary]+[enriched[i][0] for i in rare]
    entries=[enriched[i][1:] for i in rare]
    return train,entries,reverse


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    wallstart=perf_counter()
    old,vocab,c=load_checkpoint(a.base)
    if c.get("triplets")!="reconciled" or c.get("triplet_width",96)!=96 or any(c.get(k) for k in (
        "paired_replay","step_reading","typed_quantity_supervision","authentic_rationale_observer","support_route","operand_kind")):
        raise ValueError("expected unchanged reconciled warm base")
    torch.manual_seed(c["seed"])
    v,k,d,i=prepare(a.gsm,include_source_ids=True)
    if v!=vocab:
        raise ValueError("base vocabulary differs")
    regular,enriched,g=corpus(a.gsm,v,i["enhanced"],k,a.review)
    samples=d["enhanced"]["train"]
    model=OperationTriplets(len(v),True,True,rationale_head=True)
    shared=old.state_dict()
    missing,unexpected=model.load_state_dict(shared,strict=False)
    if missing!=["rationale_head.query.weight"] or unexpected:
        raise ValueError("planner trunk doesn't match exactly")
    bank=old.emb.weight.detach().clone()
    trainable=[p for n,p in model.named_parameters() if not n.startswith("rationale_head.")]
    opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    cfg=dict(c,authentic_rationale_observer=a.arm,auxiliary_weight=AUX,steps_train=a.steps,
             source_sha256=g["source_sha256"],review_sha256=g["fresh_sample_sha256"],
             initial_sha256=sha256(a.base.read_bytes()).hexdigest(),case_count=len(enriched),
             authentic_pool=len(regular),sampler="24 general + 8 anchored, fixed RNG",
             excluded_review_records=48)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    groups=Counter()
    if a.resume:
        b=torch.load(ck,weights_only=True,map_location="cpu")
        if b["contract"]!=cfg or not 0<b["step"]<=a.steps:
            raise ValueError("resume contract mismatch")
        model.load_state_dict(b["model"])
        opt.load_state_dict(b["optimizer"])
        first=b["step"];history=b["history"];groups.update(history[-1]["cumulative"])
    else:
        if ck.exists():
            raise FileExistsError(ck)
        first=0;history=[]
    start,cpu=perf_counter(),process_time()
    model.train()
    for j in range(first+1,a.steps+1):
        selected,entries,order=sampled_step(regular,enriched,c["seed"],j)
        data=[samples[z] for z in selected]
        x,pos,has,op,left,right=batch(data,np.arange(len(data)))
        for k,(at,_,_) in enumerate(entries):
            if not 0<=at<len(data[24+k][2]):
                raise ValueError("anchor not on aligned active gold step")
        out=model(x,pos,has,op.shape[1],with_cube=True,with_action_states=True)
        good=preceding_good(out[:3],(op,left,right))
        label=torch.tensor(order,dtype=torch.long)
        rows=torch.arange(24,len(data))
        steps=torch.tensor([at for at,_,_ in entries])
        target=[]
        for flip,(_,a_ids,b_ids) in zip(order,entries,strict=True):
            a_vec,b_vec=bank[a_ids].mean(0),bank[b_ids].mean(0)
            target.append(torch.stack((b_vec,a_vec) if flip else (a_vec,b_vec)))
        auxiliary,observed=observer_loss(model.rationale_head,out[-1],good,(rows,steps,label),torch.stack(target),
                                         linked=a.arm=="linked")
        main=triplet_loss(out[0],out[3],op,left,right)
        opt.zero_grad(set_to_none=True)
        loss=main if auxiliary is None else main+AUX*auxiliary
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.)
        torch.nn.utils.clip_grad_norm_(model.rationale_head.parameters(),1.)
        opt.step()
        groups["candidate_positions"]+=len(entries);groups["usable_positions"]+=observed
        for step,ok in zip(steps.tolist(),good[rows,steps].tolist(),strict=True):
            groups[f"step_{step+1}_candidates"]+=1
            groups[f"step_{step+1}_used"]+=int(ok)
        if j%100==0 or j==a.steps:
            z=dict(step=j,plan_loss=float(main.detach()),rationale_loss=None if auxiliary is None else float(auxiliary.detach()),
                   usable_in_last_batch=observed,cumulative=dict(groups))
            history.append(z)
            save(ck,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),contract=cfg,
                         history=history))
            print(json.dumps(z),flush=True)
    result=dict(config=cfg,steps=a.steps,starting_step=first,history=history,groups=dict(groups),
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                total_seconds=perf_counter()-wallstart,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,vocab=np.asarray(v),metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{n:x.detach().numpy() for n,x in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","review","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("detached","linked"),required=True)
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=1000:
        p.error("pilot steps outside configured budget")
    print(json.dumps(run(a),sort_keys=True,indent=2))
