"""Matched lexical locality on oracle-prefix final-action prediction.

Both arms retain identical official TRAIN records, numeric values, physical
indices and correct diagnostic prefix. No semantics/context extraction failure
can discard a row or become an extra answer label.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from learned_arithmetic_chain import save
from portable_optimizer import dump,public_model,restore
from train_neural_final_action_probe_v55 import (
    BATCH, OPS, _json, _row, _sha, action_loss, training_records,
)

SCHEMA="vm-neural-final-action-local-v58"
ARMS=("local","global")
FIXED_TRAIN_SHA256="0a3bc9ad8c8c48c9d1525e3f07ff199cbe2bbac166bfe2139bdd4f7d347b05e2"


def draw_rows(seed,step,count):
    """Exact V55 full-text uniform update schedule for this cohort."""
    return np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,count,BATCH)


def window_receipt(batch,records,gold,*,radius):
    """Record public local-window coverage, not semantic clause success.

    Matches the forward window exactly (same punctuation segment, bounded
    token distance, no numeric tokens). The alpha-only diagnostic additionally
    distinguishes punctuation-only windows. Neither alters sample eligibility.
    """
    from neural_transfer_story import tokenize

    from neural_final_action_local_v58 import LOCAL_RADIUS, lexical_candidate_mask

    if radius!=LOCAL_RADIUS:
        raise ValueError("diagnostic radius must match the frozen readout")
    pos,visible,segments=batch["num_pos"],batch["num_mask"],batch["sentence_ids"]
    scope=lexical_candidate_mask(pos,visible,batch["lexical"]&batch["mask"],segments,arm="local")
    alpha=torch.zeros_like(batch["mask"])
    for j,r in enumerate(records):
        tokens,*_=tokenize(r["prompt"])
        alpha[j,:len(tokens)]=torch.tensor([any(c.isalpha() for c in t) for t in tokens],device=pos.device)
    exists=scope.any(-1)
    letters=(scope&alpha[:,None,:]).any(-1)
    i=torch.arange(len(records),device=pos.device)
    g=gold[:,0]
    if not visible[i,g].all():
        raise ValueError("diagnostic gold pointer absent from physical mask")
    return dict(rows=len(records),candidates=int(visible.sum()),
                candidate_empty_window=int((visible&~exists).sum()),
                candidate_no_letters=int((visible&~letters).sum()),
                target_empty_window=int((~exists[i,g]).sum()),
                target_no_letters=int((~letters[i,g]).sum()))


def load_model(path):
    from neural_final_action_local_v58 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid V57 final action checkpoint")
    m=Model(cfg["arm"]);m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


def score_row(model,row,*,arm="full"):
    if arm not in ("full",*ARMS):
        raise ValueError("V58 inference always uses full text")
    from neural_final_action_local_v58 import score_row as scoring
    return scoring(model,row,arm="full")


def fit(a):
    from neural_final_action_local_v58 import LOCAL_RADIUS,LEXICAL_WEIGHT,Model,collate

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0,w0=process_time(),perf_counter()
    raw,corpus=training_records(a.source,disjoint_prior_train=True)
    if len(raw)!=429 or _sha(_json(raw))!=FIXED_TRAIN_SHA256 or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("insufficient or duplicated official TRAIN examples")
    checked=[_row(r,supervised=True) for r in raw]
    if set(r[3][1] for r in checked)!=set(range(len(OPS))):
        raise ValueError("TRAIN cohort lacks an operation class")
    window=Counter()
    for start0 in range(0,len(raw),32):
        current=raw[start0:start0+32]
        batch0, gold0=collate(current,arm="full",supervised=True)
        window.update(window_receipt(batch0,current,gold0,radius=LOCAL_RADIUS))
    if window["rows"]!=len(raw):
        raise ValueError("diagnostic must retain every verified TRAIN example")
    def draw(step):
        return draw_rows(a.seed,step,len(raw))
    h=sha256()
    for j in range(1,a.steps+1):
        h.update(draw(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model(a.arm)
    coverage=dict(rows=len(raw),depth_hist=dict(Counter(str(r["depth"]) for r in raw)),
                  operation_hist=dict(Counter(r["operation"] for r in raw)),
                  known_prefix_left=sum(r["prefix_is_left"] for r in raw),
                  known_prefix_right=sum(not r["prefix_is_left"] for r in raw),
                  physical_alternative_occurrences=sum(len(r[1])-1 for r in checked))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,oracle_prefix_diagnostic=True,
             split="official TRAIN only; never load held in fitting or selection",coverage=coverage, lexical_window_receipt=dict(window),
             lexical_radius=LOCAL_RADIUS, lexical_weight=LEXICAL_WEIGHT,
             clause_note="punctuation segments only, no semantics or posthoc filtering",
             disjoint_prior_train=True, model_arm="full",
             lexical_context_arm=a.arm, sampler_formula="exact V55 full-text uniform draw",
             architecture_sha256=_sha(Path(__file__).with_name("neural_final_action_local_v58.py").read_bytes()),
             v55_code_sha256=_sha(Path(__file__).with_name("train_neural_final_action_probe_v55.py").read_bytes()),
             source_sha256=_sha(a.source.read_bytes()),data_sha256=_sha(_json(raw)),
             common_input_sha256=_sha(_json([r[:3] for r in checked])),
             target_sha256=_sha(_json([r[3] for r in checked])),order_sha256=h.hexdigest(),
             generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
             code_sha256=_sha(Path(__file__).read_bytes()),
             initial_sha256=_sha(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())),
             parameters=sum(t.numel() for t in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    weights=a.out/"weights.npz"
    portable=a.out/"optimizer.npz"
    if a.resume:
        if not checkpoint.exists():
            restore(weights,portable,checkpoint)
        packet=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if packet["contract"]!=cfg or not 0<packet["step"]<=a.steps:
            raise ValueError("changed V58 final action TRAIN contract")
        model.load_state_dict(packet["model"])
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        expected_resume=list(range(100,start+1,100))
        if start==a.steps and start not in expected_resume:
            expected_resume.append(start)
        if [r["step"] for r in history]!=expected_resume:
            raise ValueError("native checkpoint history is incomplete")
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start,history=0,[]
    tc,tw=t0,w0
    prior_cpu=sum(r["cpu"] for r in history)
    prior_wall=sum(r["wall"] for r in history)
    for step in range(start+1,a.steps+1):
        x,y=collate([raw[i] for i in draw(step)],arm="full",supervised=True)
        loss,counts=action_loss(model(**x),y,x["num_mask"])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite final action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),cpu=nc-tc,wall=nw-tw,**counts))
            save(checkpoint,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                                 optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            tc,tw=nc,nw
    expected=sorted(set(range(100,a.steps+1,100))|{a.steps})
    if [r["step"] for r in history]!=expected or not checkpoint.is_file():
        raise RuntimeError("native checkpoint schedule incomplete")
    temporary=weights.with_suffix(".tmp")
    if not weights.exists() or start<a.steps:
        with temporary.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
        temporary.replace(weights)
    # Export a non-pickle continuation companion, always verify equality with native state.
    draft=a.out/"optimizer.pending.npz"
    draft.unlink(missing_ok=True)
    dump(checkpoint,weights,draft)
    draft.replace(portable)
    result=dict(config=cfg,results=coverage,steps=a.steps,starting_step=start,history=history,
                cpu_seconds=prior_cpu+process_time()-t0,wall_seconds=prior_wall+perf_counter()-w0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_bytes=weights.stat().st_size,weights_sha256=_sha(weights.read_bytes()),
                native_bytes=checkpoint.stat().st_size,native_sha256=_sha(checkpoint.read_bytes()),
                optimizer_bytes=portable.stat().st_size,optimizer_sha256=_sha(portable.read_bytes()))
    temp=a.out/"result.tmp"; temp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650:
        p.error("bounded final-action diagnostic")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
