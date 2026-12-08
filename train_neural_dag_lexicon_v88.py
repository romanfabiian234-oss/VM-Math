"""V88 matched exact TRAIN-only word IDs versus original CRC IDs; neutral V79 model in both."""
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
from train_neural_grounded_dag_v79 import BATCH,PIN,coverage,draw,objective,schedule

SCHEMA = "vm-neural-dag-lexicon-v88"
ARMS = ("exact","hash")
V79_DATA_SHA256="8f1530ad80b3b51e001c03b9e6dbe378169b0ce04d1f058cabc398217f11c7a9"


def load_model(path):
    from neural_grounded_dag_v79 import Model
    from vm_dag_lexical_ids_v88 import validate_lexicon

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid lexical ID V88 checkpoint")
    if cfg.get("allow_same_ref") is not True:
        raise ValueError("invalid V88 repeated-reference contract")
    validate_lexicon(cfg["lexicon"],expected_sha256=cfg["lexicon_sha256"])
    model=Model("neutral",allow_same_ref=True)
    model._v88_lexicon=cfg["lexicon"] if cfg["arm"]=="exact" else None
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    from neural_grounded_dag_v79 import choose
    from vm_dag_lexical_ids_v88 import collate

    if not hasattr(model,"_v88_lexicon"):
        raise ValueError("V88 scorer requires model and frozen TRAIN lexicon attachment")
    x=collate([row.get("prompt",row.get("text")) if isinstance(row,dict) else row],lexicon=model._v88_lexicon)
    decoded=choose(model(**x,dynamic=True),num_count=int(x["num_mask"][0].sum()),row=0,allow_same_ref=True)
    if "path" not in decoded:
        decoded=dict(decoded,path=decoded.get("plan"))
    return decoded


def fit(a):
    from neural_grounded_dag_v79 import Model,targets
    from vm_dag_lexical_ids_v88 import build,collate,lexicon_sha256,validate_lexicon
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
    lexicon=build(texts)
    digest_lex=lexicon_sha256(lexicon)
    validate_lexicon(lexicon,expected_sha256=digest_lex)
    selected=lexicon if a.arm=="exact" else None
    counts["lexicon_ids"]=len(lexicon)
    changed_ids=0
    for k in range(0,len(rows),32):
        common=texts[k:k+32]
        old=collate(common,lexicon=None)
        new=collate(common,lexicon=lexicon)
        if set(old)!=set(new) or any(not torch.equal(old[name],new[name]) for name in old if name!="words"):
            raise ValueError("exact lexicon altered nonword input tensors")
        changed_ids+=int(old["words"].ne(new["words"]).sum())
        block=new if a.arm=="exact" else old
        for i,row in enumerate(rows[k:k+32]):
            if block["num_pos"][i][block["num_mask"][i]].tolist()!=list(row["numeric_token_indices"]):
                raise ValueError("verified TRAIN numeral positions disagree with public tokenizer")
        targets(plans[k:k+32],block["num_mask"],allow_same_ref=True)

    counts["changed_word_occurrences"]=changed_ids
    if changed_ids<=0:
        raise ValueError("exact-ID arm does not change any occurrence")

    order=sha256()
    for step in range(1,a.steps+1):
        order.update(draw(a.seed,step,len(rows)).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model("neutral",allow_same_ref=True)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             batch_size=BATCH,lr=.003,weight_decay=.01,training_split="pinned official GSM8K TRAIN only",
             teacher_forcing=False,oracle_prefix=False,arithmetic_in_forward=False,allow_same_ref=True,
             objective="mean of left/right physical or prior-slot CE + op CE + .5 stop CE (executed actions only)",
             coverage=counts,source_sha256=digest,inputs_sha256=_sha(_json(texts)),
             model_arm="neutral",word_ids="train-exact" if a.arm=="exact" else "legacy-crc",
             lexicon=lexicon,lexicon_sha256=digest_lex,
             tokenizer_code_sha256=_sha(Path(__file__).with_name("vm_dag_lexical_ids_v88.py").read_bytes()),
             v79_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_grounded_dag_v79.py").read_bytes()),
             targets_sha256=_sha(_json(plans)),data_sha256=_sha(_json(rows)),order_sha256=order.hexdigest(),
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
            raise ValueError("changed V88 resume contract")
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start,history=state["step"],state["history"]
        if [item["step"] for item in history]!=schedule(start,terminal=start==a.steps):
            raise ValueError("native checkpoint history is incomplete")
    elif any(p.exists() for p in (native,weights,portable)):
        raise FileExistsError("existing V88 fit artifacts")
    previous_cpu=sum(h["cpu"] for h in history)
    previous_wall=sum(h["wall"] for h in history)
    ct,wt=c0,w0
    checkpoints=set(schedule(a.steps,terminal=True))
    for j in range(start+1,a.steps+1):
        idx=draw(a.seed,j,len(rows))
        x=collate([texts[i] for i in idx],lexicon=selected)
        y=targets([plans[i] for i in idx],x["num_mask"],allow_same_ref=True)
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
    result=dict(config={k:v for k,v in cfg.items() if k!="lexicon"},results=counts,history=history,steps=a.steps,starting_step=start,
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
        p.error("V88 bounded CPU training: 1–650 steps")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
