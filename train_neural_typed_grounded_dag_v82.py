"""Matched V82 learned reference-type prior vs neutral, strict official TRAIN only."""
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

SCHEMA = "vm-neural-typed-grounded-dag-v82"
ARMS = ("active","detached")
TYPE_WEIGHT=.25
V79_DATA_SHA256="8f1530ad80b3b51e001c03b9e6dbe378169b0ce04d1f058cabc398217f11c7a9"


def matched_loss(out,y,num_mask):
    from neural_typed_grounded_dag_v82 import reference_type_targets,reference_type_loss

    plan,metrics=objective(out,y)
    types=reference_type_targets(y,num_mask)
    type_ce,type_receipt=reference_type_loss(out,types)
    loss=plan+TYPE_WEIGHT*type_ce
    return loss,dict(metrics,plan_loss=float(plan.detach()),type_ce=float(type_ce.detach()),
                     type_receipt=type_receipt)


def load_model(path):
    from neural_typed_grounded_dag_v82 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid typed grounded DAG V82 checkpoint")
    if cfg.get("allow_same_ref") is not True:
        raise ValueError("invalid V82 repeated-reference contract")
    model=Model(cfg["arm"],allow_same_ref=True)
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    from neural_typed_grounded_dag_v82 import collate,choose

    x=collate([row.get("prompt",row.get("text")) if isinstance(row,dict) else row])
    decoded=choose(model(**x,dynamic=True),num_count=int(x["num_mask"][0].sum()),row=0,allow_same_ref=True)
    if "path" not in decoded:
        decoded=dict(decoded,path=decoded.get("plan"))
    return decoded


def fit(a):
    from neural_typed_grounded_dag_v82 import Model,collate,targets,reference_type_targets
    import vm_gsm8k_grounded_dag_v79 as data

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
    texts=[r["prompt"] for r in rows]
    plans=[r["path"] for r in rows]
    type_coverage=Counter()
    canonical_types=[]
    for k in range(0,len(rows),32):
        block=collate(texts[k:k+32])
        for i,row in enumerate(rows[k:k+32]):
            if block["num_pos"][i][block["num_mask"][i]].tolist()!=list(row["numeric_token_indices"]):
                raise ValueError("verified TRAIN numeral positions disagree with public tokenizer")
        y=targets(plans[k:k+32],block["num_mask"],allow_same_ref=True)
        t=reference_type_targets(y,block["num_mask"])
        for j,p in enumerate(plans[k:k+32]):
            classified=[[int(t[side][j,s]) for side in ("left","right")] for s in range(len(p))]
            expected=[[int(action[side][0]=="step") for side in ("left","right")] for action in p]
            if classified!=expected:
                raise ValueError("reference type conflicts with verified raw/prior provenance")
            canonical_types.append(classified)
        for side in ("left","right"):
            typ=t[side]
            for c,name in ((0,"raw"),(1,"prior")):
                type_coverage[f"{side}_{name}"]+=int(typ.eq(c).sum())
    if len(type_coverage)!=4 or min(type_coverage.values())<=0:
        raise ValueError("strict corpus lacks coverage in a reference-type head")
    counts["reference_type_labels"]=dict(type_coverage)

    order=sha256()
    for step in range(1,a.steps+1):
        order.update(draw(a.seed,step,len(rows)).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model(a.arm,allow_same_ref=True)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             batch_size=BATCH,lr=.003,weight_decay=.01,training_split="pinned official GSM8K TRAIN only",
             teacher_forcing=False,oracle_prefix=False,arithmetic_in_forward=False,allow_same_ref=True,
             objective="V79 pointer/op/stop + .25 mean reference-type CE in BOTH arms",
             type_weight=TYPE_WEIGHT, reference_targets_sha256=_sha(_json(canonical_types)),
             reference_prior="learned" if a.arm=="active" else "neutral",
             coverage=counts,source_sha256=digest,inputs_sha256=_sha(_json(texts)),
             targets_sha256=_sha(_json(plans)),data_sha256=_sha(_json(rows)),order_sha256=order.hexdigest(),
             architecture_sha256=_sha(Path(__file__).with_name("neural_typed_grounded_dag_v82.py").read_bytes()),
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
            raise ValueError("changed V82 resume contract")
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start,history=state["step"],state["history"]
        if [item["step"] for item in history]!=schedule(start,terminal=start==a.steps):
            raise ValueError("native checkpoint history is incomplete")
    elif any(p.exists() for p in (native,weights,portable)):
        raise FileExistsError("existing V82 fit artifacts")
    previous_cpu=sum(h["cpu"] for h in history)
    previous_wall=sum(h["wall"] for h in history)
    ct,wt=c0,w0
    checkpoints=set(schedule(a.steps,terminal=True))
    for j in range(start+1,a.steps+1):
        idx=draw(a.seed,j,len(rows))
        x=collate([texts[i] for i in idx])
        y=targets([plans[i] for i in idx],x["num_mask"],allow_same_ref=True)
        # Only raw collated inputs reach the model; original official reasoning never does.
        loss,metrics=matched_loss(model(**x),y,x["num_mask"])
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
        p.error("V82 bounded CPU training: 1–650 steps")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
