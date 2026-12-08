"""V87 matched paired margin on raw physical pointers; official + original synthetic TRAIN only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import dump, public_model, restore
from train_neural_transfer_story import _json, _sha
from train_neural_grounded_dag_v79 import BATCH, PIN, coverage, draw, objective, schedule

SCHEMA = "vm-neural-dag-counterfactual-v87"
ARMS = ("active","control")
AUTHENTIC=16
PAIR_BATCH=4
PAIR_WEIGHT=.35
PAIR_MARGIN=.7
V79_DATA_SHA256="8f1530ad80b3b51e001c03b9e6dbe378169b0ce04d1f058cabc398217f11c7a9"


def pair_draw(seed,step,n):
    return np.random.default_rng(np.random.SeedSequence([870131,seed,step])).choice(n,PAIR_BATCH,replace=False)


def pair_indices(anchor):
    return torch.arange(anchor,anchor+2*PAIR_BATCH,dtype=torch.long).reshape(PAIR_BATCH,2)


def validate_pairs(samples,authentic):
    from neural_transfer_story import tokenize

    if len(samples)!=432 or len({r["id"] for r in samples})!=len(samples):
        raise ValueError("expected 216 distinct two-row training pairs")
    if len({r["prompt"] for r in samples})!=len(samples) or ({r["prompt"] for r in samples}&{r["prompt"] for r in authentic}):
        raise ValueError("duplicate synthetic prompts or exact authentic overlap")
    switched=0
    ids=set()
    for a,b in zip(samples[::2],samples[1::2],strict=True):
        if a["pair_id"]!=b["pair_id"] or a["pair_id"] in ids or len(a["path"])!=len(b["path"]):
            raise ValueError("malformed counterfactual pair")
        ids.add(a["pair_id"])
        wa,na,_,qa,_=tokenize(a["prompt"])
        wb,nb,_,qb,_=tokenize(b["prompt"])
        if [wa[i] for i in na]!=[wb[i] for i in nb] or wa[qa:]!=wb[qb:] or Counter(wa)!=Counter(wb):
            raise ValueError("counterfactual changed numeral inventory, question, or lexical multiset")
        switches=sum(
            x[side][0]==y[side][0]=="raw" and x[side][1]!=y[side][1]
            for x,y in zip(a["path"],b["path"],strict=True) for side in ("left","right")
        )
        if switches==0:
            raise ValueError("counterfactual has no supervised physical pointer switch")
        switched+=switches
    return dict(synthetic_rows=len(samples),synthetic_pairs=len(ids),physical_pointer_switches=switched)


def matched_loss(out,y,pairs,arm):
    from neural_dag_counterfactual_margin_v87 import counterfactual_pointer_margin

    if arm not in ARMS:
        raise ValueError("invalid V87 auxiliary arm")
    ce,metrics=objective(out,y)
    aux,n=counterfactual_pointer_margin(out,y,pairs,margin=PAIR_MARGIN)
    if n<2*PAIR_BATCH:
        raise ValueError("missing physical switches in one or more synthetic twins")
    return ce+(PAIR_WEIGHT if arm=="active" else 0.)*aux,dict(
        metrics,base_ce=float(ce.detach()),pair_loss=float(aux.detach()),paired_direction_count=n)


def load_model(path):
    from neural_dag_local_pointer_v86 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid lexical pointer V87 checkpoint")
    if cfg.get("allow_same_ref") is not True:
        raise ValueError("invalid V87 repeated-reference contract")
    model=Model("active",allow_same_ref=True)
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    from neural_dag_local_pointer_v86 import collate,choose

    x=collate([row.get("prompt",row.get("text")) if isinstance(row,dict) else row])
    decoded=choose(model(**x,dynamic=True),num_count=int(x["num_mask"][0].sum()),row=0,allow_same_ref=True)
    if "path" not in decoded:
        decoded=dict(decoded,path=decoded.get("plan"))
    return decoded


def fit(a):
    from neural_dag_local_pointer_v86 import Model,collate,targets
    import vm_gsm8k_grounded_dag_v79 as data
    import vm_dag_counterbalanced_pairs_v87 as twins

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c0,w0=process_time(),perf_counter()
    digest=_sha(a.source.read_bytes())
    if digest!=PIN:
        raise ValueError("official TRAIN source digest mismatch")
    rows=list(data.training_rows(source=a.source,limit=127,include_division=False))
    if len(rows)!=381 or _sha(_json(rows))!=V79_DATA_SHA256:
        raise ValueError("strict cohort differs from actual V79 baseline")
    counts=coverage(rows)
    pairs_source=list(twins.training_rows(a.seed,parents=216))
    pair_counts=validate_pairs(pairs_source,rows)
    counts.update(pair_counts)
    texts=[r["prompt"] for r in rows]
    plans=[r["path"] for r in rows]
    for k in range(0,len(rows),32):
        block=collate(texts[k:k+32])
        for i,row in enumerate(rows[k:k+32]):
            if block["num_pos"][i][block["num_mask"][i]].tolist()!=list(row["numeric_token_indices"]):
                raise ValueError("verified TRAIN numeral positions disagree with public tokenizer")
        targets(plans[k:k+32],block["num_mask"],allow_same_ref=True)

    order=sha256()
    for step in range(1,a.steps+1):
        order.update(draw(a.seed,step,len(rows))[:AUTHENTIC].astype("<i8",copy=False).tobytes())
    pair_order=sha256()
    for step in range(1,a.steps+1):
        pair_order.update(pair_draw(a.seed,step,len(pairs_source)//2).astype("<i8",copy=False).tobytes())
    for k in range(0,len(pairs_source),32):
        sample=pairs_source[k:k+32]
        batch=collate([r["prompt"] for r in sample])
        for i,row in enumerate(sample):
            if batch["num_pos"][i][batch["num_mask"][i]].tolist()!=list(row["numeric_token_indices"]):
                raise ValueError("synthetic TRAIN numeral positions disagree with public tokenizer")
        targets([r["path"] for r in sample],batch["num_mask"],allow_same_ref=True)
    torch.manual_seed(a.seed)
    model=Model("active",allow_same_ref=True)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             batch_size=BATCH,lr=.003,weight_decay=.01,training_split="pinned official GSM8K TRAIN plus separately original paired synthetic TRAIN",
             teacher_forcing=False,oracle_prefix=False,arithmetic_in_forward=False,allow_same_ref=True,
             objective="V79 means plus computed .35 paired RAW margin for active only",
             model_arm="active", pair_margin=PAIR_MARGIN,pair_weight=PAIR_WEIGHT,
             authentic_batch=AUTHENTIC,pair_batch=PAIR_BATCH,pair_order_sha256=pair_order.hexdigest(),
             pair_input_sha256=_sha(_json([r["prompt"] for r in pairs_source])),
             pair_target_sha256=_sha(_json([r["path"] for r in pairs_source])),
             pair_generator_sha256=_sha(Path(twins.__file__).read_bytes()),
             pair_loss_sha256=_sha(Path(__file__).with_name("neural_dag_counterfactual_margin_v87.py").read_bytes()),
             coverage=counts,source_sha256=digest,inputs_sha256=_sha(_json(texts)),
             targets_sha256=_sha(_json(plans)),data_sha256=_sha(_json(rows)),order_sha256=order.hexdigest(),
             architecture_sha256=_sha(Path(__file__).with_name("neural_dag_local_pointer_v86.py").read_bytes()),
             v79_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_grounded_dag_v79.py").read_bytes()),
             data_code_sha256=_sha(Path(data.__file__).read_bytes()),code_sha256=_sha(Path(__file__).read_bytes()),
             initial_sha256=_sha(b"".join(x.detach().numpy().tobytes() for x in model.state_dict().values())),
             parameters=sum(v.numel() for v in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    native,weights,portable=(a.out/n for n in ("resume.pt","weights.npz","optimizer.npz"))
    start,history=0,[]
    if a.resume:
        if not native.exists():
            restore(weights,portable,native)
        state=torch.load(native,map_location="cpu",weights_only=True)
        if state["contract"]!=cfg or not 0<state["step"]<=a.steps:
            raise ValueError("changed V87 resume contract")
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start,history=state["step"],state["history"]
        if [item["step"] for item in history]!=schedule(start,terminal=start==a.steps):
            raise ValueError("native checkpoint history is incomplete")
    elif any(p.exists() for p in (native,weights,portable)):
        raise FileExistsError("existing V87 fit artifacts")
    previous_cpu=sum(h["cpu"] for h in history)
    previous_wall=sum(h["wall"] for h in history)
    ct,wt=c0,w0
    checkpoints=set(schedule(a.steps,terminal=True))
    for j in range(start+1,a.steps+1):
        idx=draw(a.seed,j,len(rows))[:AUTHENTIC]
        src=[pairs_source[2*i+d] for i in pair_draw(a.seed,j,len(pairs_source)//2) for d in (0,1)]
        x=collate([texts[i] for i in idx]+[r["prompt"] for r in src])
        y=targets([plans[i] for i in idx]+[r["path"] for r in src],x["num_mask"],allow_same_ref=True)
        # Only raw collated inputs reach the model; original official reasoning never does.
        loss,metrics=matched_loss(model(**x),y,pair_indices(AUTHENTIC),a.arm)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if j in checkpoints:
            c,w=process_time(),perf_counter()
            history.append(dict(step=j,loss=float(loss.detach()),cpu=c-ct,wall=w-wt,**metrics))
            ct,wt=c,w
            save(native,dict(step=j,contract=cfg,history=history,model=model.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
    if [h["step"] for h in history]!=sorted(checkpoints) or not native.is_file():
        raise RuntimeError("incomplete checkpoint schedule")
    if not weights.exists() or start<a.steps:
        write=weights.with_suffix(".tmp")
        with write.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
        write.replace(weights)
    candidate=a.out/"optimizer.pending.npz"
    candidate.unlink(missing_ok=True)
    dump(native,weights,candidate)
    candidate.replace(portable)
    result=dict(config=cfg,results=counts,history=history,steps=a.steps,starting_step=start,
                cpu_seconds=previous_cpu+process_time()-c0,wall_seconds=previous_wall+perf_counter()-w0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for name,path in (("weights",weights),("optimizer",portable),("native",native)):
        result[f"{name}_sha256"]=_sha(path.read_bytes())
        result[f"{name}_bytes"]=path.stat().st_size
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=450)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650:
        p.error("V87 bounded CPU training: 1–650 steps")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
