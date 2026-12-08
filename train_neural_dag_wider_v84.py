"""Matched wider-ceiling authentic trajectory exposure; V79 neutral raw-only planner in both arms."""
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
from train_neural_grounded_dag_v79 import BATCH, PIN, coverage, draw, objective, schedule, score_row

SCHEMA = "vm-neural-dag-wider-v84"
ARMS = ("narrow","wide")
V79_DATA_SHA256="8f1530ad80b3b51e001c03b9e6dbe378169b0ce04d1f058cabc398217f11c7a9"


def verify_match(nidx,widx,control,wide):
    """Keep depth and final op exact; diagnose width and actual ceiling exposure."""
    if len(nidx)!=len(widx):
        raise ValueError("matched sampler changed rows per batch")
    c=Counter()
    for i,j in zip(nidx,widx,strict=True):
        a,b=control[i],wide[j]
        if len(a["path"])!=len(b["path"]) or a["path"][-1]["op"]!=b["path"][-1]["op"]:
            raise ValueError("wide sampler changed depth or final operator")
        c["total"]+=1
        if a["id"]==b["id"]:
            c["anchor"]+=1
        else:
            if b["provenance"]["max_visible_or_trace"]<=127:
                raise ValueError("replacement was not truly outside narrow ceiling")
            c["new"]+=1
            c["new_same_width"]+=int(len(b["numeric_token_indices"])==len(a["numeric_token_indices"]))
            c["new_same_operator_sequence"]+=int([x["op"] for x in a["path"]]==[x["op"] for x in b["path"]])
    return dict(c)


def load_model(path):
    from neural_grounded_dag_v79 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid wider DAG V84 checkpoint")
    if cfg.get("allow_same_ref") is not True:
        raise ValueError("invalid V84 repeated-reference contract")
    model=Model("neutral",allow_same_ref=True)
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


def fit(a):
    from neural_grounded_dag_v79 import Model,collate,targets
    import vm_gsm8k_grounded_dag_v79 as data
    from vm_dag_wider_training_v84 import MatchedSampler

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c0,w0=process_time(),perf_counter()
    digest=_sha(a.source.read_bytes())
    if digest!=PIN:
        raise ValueError("official TRAIN source digest mismatch")
    control=list(data.training_rows(source=a.source,limit=127,include_division=False))
    wide=list(data.training_rows(source=a.source,limit=511,include_division=False))
    if len(control)!=381 or _sha(_json(control))!=V79_DATA_SHA256:
        raise ValueError("strict narrow cohort differs from actual V79 baseline")
    if len(wide)<=len(control) or len({r["id"] for r in wide})!=len(wide):
        raise ValueError("wide cohort did not add unique authentic TRAIN cases")
    wide_by_id={r["id"]:r for r in wide}
    if any(wide_by_id.get(r["id"])!=r for r in control):
        raise ValueError("higher ceiling changed a shared verified row")
    counts=dict(narrow=coverage(control),eligible_wide=coverage(wide))
    counts["eligible_wide"]["numeric_bound"]=511
    counts["wide_only_rows"]=len(wide)-len(control)
    for k in range(0,len(wide),32):
        block=collate([r["prompt"] for r in wide[k:k+32]])
        for i,row in enumerate(wide[k:k+32]):
            if block["num_pos"][i][block["num_mask"][i]].tolist()!=list(row["numeric_token_indices"]):
                raise ValueError("verified TRAIN numeral positions disagree with public tokenizer")
        targets([r["path"] for r in wide[k:k+32]],block["num_mask"],allow_same_ref=True)

    original_order,wider_order=sha256(),sha256()
    match_counts,match_levels=Counter(),Counter()
    distinct_new=set()
    sampler=MatchedSampler(control,wide,a.seed)
    batches=[]
    for step in range(1,a.steps+1):
        narrow_idx=draw(a.seed,step,len(control))
        wide_idx,levels=sampler.draw(narrow_idx.tolist(),step=step)
        actual=verify_match(narrow_idx,wide_idx,control,wide)
        if actual.get("new")!=8 or actual.get("new_same_width")!=8 or levels.count("exact_width")!=8 or levels.count("unchanged")!=16:
            raise ValueError(f"NO-GO: cannot exactly match 8 per-step substitutions at update {step}: {actual}")
        match_counts.update(actual)
        match_levels.update(levels)
        distinct_new.update(wide[j]["id"] for j,level in zip(wide_idx,levels,strict=True) if level!="unchanged")
        original_order.update(narrow_idx.astype("<i8",copy=False).tobytes())
        wider_order.update(np.asarray(wide_idx,dtype="<i8").tobytes())
        batches.append((narrow_idx,tuple(wide_idx)))
    if match_counts["new"]<=0:
        raise ValueError("wide arm did not sample any truly new TRAIN cases")
    counts["matched_schedule"]=dict(match_counts,levels=dict(match_levels),distinct_new_contexts=len(distinct_new))
    torch.manual_seed(a.seed)
    model=Model("neutral",allow_same_ref=True)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             batch_size=BATCH,lr=.003,weight_decay=.01,training_split="pinned official GSM8K TRAIN only",
             teacher_forcing=False,oracle_prefix=False,arithmetic_in_forward=False,allow_same_ref=True,
             objective="mean of left/right physical or prior-slot CE + op CE + .5 stop CE (executed actions only)",
             coverage=counts,source_sha256=digest,model_arm="neutral",
             narrow_data_sha256=_sha(_json(control)),wide_data_sha256=_sha(_json(wide)),
             narrow_inputs_sha256=_sha(_json([r["prompt"] for r in control])),
             wide_inputs_sha256=_sha(_json([r["prompt"] for r in wide])),
             narrow_targets_sha256=_sha(_json([r["path"] for r in control])),
             wide_targets_sha256=_sha(_json([r["path"] for r in wide])),
             order_sha256=original_order.hexdigest(),wide_order_sha256=wider_order.hexdigest(),
             matching_code_sha256=_sha(Path(__file__).with_name("vm_dag_wider_training_v84.py").read_bytes()),
             v79_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_grounded_dag_v79.py").read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_grounded_dag_v79.py").read_bytes()),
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
            raise ValueError("changed V84 resume contract")
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start,history=state["step"],state["history"]
        if [item["step"] for item in history]!=schedule(start,terminal=start==a.steps):
            raise ValueError("native checkpoint history is incomplete")
    elif any(p.exists() for p in (native,weights,portable)):
        raise FileExistsError("existing V84 fit artifacts")
    previous_cpu=sum(h["cpu"] for h in history)
    previous_wall=sum(h["wall"] for h in history)
    ct,wt=c0,w0
    checkpoints=set(schedule(a.steps,terminal=True))
    for j in range(start+1,a.steps+1):
        pidx,widx=batches[j-1]
        idx,cohort=(pidx,control) if a.arm=="narrow" else (widx,wide)
        sample=[cohort[i] for i in idx]
        x=collate([r["prompt"] for r in sample])
        y=targets([r["path"] for r in sample],x["num_mask"],allow_same_ref=True)
        # Only raw collated inputs reach the model; original official reasoning never does.
        loss,metrics=objective(model(**x),y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if j in checkpoints:
            c,w=process_time(),perf_counter()
            history.append(dict(step=j,loss=float(loss.detach()),cpu=c-ct,wall=w-wt,
                                matched_batch=verify_match(pidx,widx,control,wide),**metrics))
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
        p.error("V84 bounded CPU training: 1–650 steps")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
