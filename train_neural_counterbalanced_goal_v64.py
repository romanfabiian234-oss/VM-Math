"""Oracle-prefix twin ranking with operation-counterbalanced synthetic aliases."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import re
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from learned_arithmetic_chain import save
from portable_optimizer import dump,public_model,restore
from train_neural_final_action_probe_v55 import (
    BATCH, OPS, _json, _row, _sha, action_loss, training_records,
)

from train_neural_final_action_local_v58 import window_receipt

SCHEMA="vm-neural-counterbalanced-goal-v64"
ARMS=("active","detached")
TWIN_BATCH=8
TWIN_WEIGHT=.25
TWIN_MARGIN=1.
FIXED_TRAIN_SHA256="0a3bc9ad8c8c48c9d1525e3f07ff199cbe2bbac166bfe2139bdd4f7d347b05e2"


def draw_rows(seed,step,count):
    """Exact V55 full-text uniform update schedule for this cohort."""
    return np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,count,BATCH)


def load_model(path):
    from neural_paired_final_goal_v61 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid V57 final action checkpoint")
    m=Model(cfg["arm"]);m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


def score_row(model,row,*,arm="full"):
    if arm not in ("full",*ARMS):
        raise ValueError("V58 inference always uses full text")
    from neural_paired_final_goal_v61 import score_row as scoring
    return scoring(model,row,arm="full")


def verify_alias_counterbalance(old,twins):
    """Check exact V61 training examples and label balance apart from wording."""
    from neural_transfer_story import tokenize

    if len(old)!=len(twins):
        raise ValueError("V64 must preserve the V61 training cohort's ordered physical roles")
    comparable=[]
    text_edits=0
    op_count=Counter()
    sub_count=Counter()
    for prior,new in zip(old,twins,strict=True):
        p,q=_row(prior,supervised=True),_row(new,supervised=True)
        if (p[1:]!=q[1:] or any(prior[k]!=new[k] for k in ("id","parent","depth","expected"))
                or tokenize(p[0])[1]!=tokenize(q[0])[1]):
            raise ValueError("V64 alias change altered V61 numeral geometry/action labels or source ordering")
        if new["provenance"].get("v61_family")!=prior["family"] or new["provenance"].get("v64_domain")!=new["family"]:
            raise ValueError("missing validated alias domain lineage")
        comparable.append((new["id"],*q[1:]))
        text_edits+=int(p[0]!=q[0])
        domain,op=new["family"],new["operation"]
        op_count[(domain,op)]+=1
        if op=="sub":
            sub_count[(domain,new["prefix_is_left"])]+=1
    family=sorted({f for f,_ in op_count})
    alias_counts={f:{op:op_count[f,op]//2 for op in OPS} for f in family}
    orientation_counts={f:{"left":sub_count[f,True]//2,"right":sub_count[f,False]//2} for f in family}
    if (not text_edits or not family or any(v%2 for v in (*op_count.values(),*sub_count.values()))
            or any(len(set(v.values()))!=1 or min(v.values())<1 for v in alias_counts.values())
            or any(v["left"]!=v["right"] or v["left"]<1 for v in orientation_counts.values())):
        raise ValueError("alias domain is not balanced over operations and subtraction sides")
    return comparable,text_edits,alias_counts,orientation_counts


def fit(a):
    from neural_final_action_local_v58 import LOCAL_RADIUS,LEXICAL_WEIGHT
    from neural_paired_final_goal_v61 import Model,collate,paired_pointer_loss,validate_twins
    import vm_paired_final_goal_data_v64 as twin_data
    import vm_paired_final_goal_data_v61 as old_twins

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0,w0=process_time(),perf_counter()
    raw,corpus=training_records(a.source,disjoint_prior_train=True)
    if len(raw)!=429 or _sha(_json(raw))!=FIXED_TRAIN_SHA256 or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("insufficient or duplicated official TRAIN examples")
    checked=[_row(r,supervised=True) for r in raw]
    if set(r[3][1] for r in checked)!=set(range(len(OPS))):
        raise ValueError("TRAIN cohort lacks an operation class")
    twins=list(twin_data.training_rows(a.seed,parents=a.parents))
    if (len(twins)!=2*a.parents or len({r["id"] for r in twins})!=len(twins)
            or {r["id"] for r in twins}&{r["id"] for r in raw}
            or {r["prompt"] for r in twins}&{r["prompt"] for r in raw}):
        raise ValueError("synthetic twin cohort has invalid size, duplicates or TRAIN overlap")
    old=list(old_twins.training_rows(a.seed,parents=a.parents))
    comparable,text_edits,alias_counts,side_counts=verify_alias_counterbalance(old,twins)
    by_parent={}
    for i,r in enumerate(twins):
        by_parent.setdefault(r["parent"],[]).append(i)
    canonical=[]
    for pair in by_parent.values():
        if len(pair)!=2:
            raise ValueError("expected two supported goal rows per parent")
        p,q=(twins[k] for k in pair)
        validate_twins((p,q))
        if not isinstance(p["family"],str) or p["family"]!=q["family"]:
            raise ValueError("synthetic goal twins must keep the same alias family")
        a0,b0=_row(p,supervised=True),_row(q,supervised=True)
        if (p["id"]==q["id"] or p["body"]!=q["body"] or p["prompt"]==q["prompt"]
                or a0[1:3]!=b0[1:3] or a0[3][0]==b0[3][0] or a0[3][1:]!=b0[3][1:]
                or any(r["depth"]!=2 or not r["prompt"].startswith(r["body"])
                       or r["prompt"][len(r["body"]):].strip()!=r["question"].strip()
                       or re.findall(r"[0-9]+",r["body"])!=re.findall(r"[0-9]+",r["prompt"])
                       for r in (p,q))):
            raise ValueError("invalid answer-free same-body/physical inventory/provided-prefix twin")
        canonical.append((p["parent"],p["body"],a0[1],a0[2],a0[3],b0[3]))
    twin_pairs=np.asarray(list(by_parent.values()),dtype=np.int64)
    if len(twin_pairs)!=a.parents:
        raise ValueError("wrong synthetic twin parent inventory")

    window=Counter()
    for start0 in range(0,len(raw),32):
        current=raw[start0:start0+32]
        batch0, gold0=collate(current,arm="full",supervised=True)
        window.update(window_receipt(batch0,current,gold0,radius=LOCAL_RADIUS))
    if window["rows"]!=len(raw):
        raise ValueError("diagnostic must retain every verified TRAIN example")
    def draw(step):
        return draw_rows(a.seed,step,len(raw))
    def draw_twins(step):
        rng=np.random.default_rng(np.random.SeedSequence([610830,a.seed,step]))
        return twin_pairs[rng.choice(len(twin_pairs),TWIN_BATCH//2,replace=False)].flatten()

    h,twin_order=sha256(),sha256()
    for j in range(1,a.steps+1):
        h.update(draw(j).astype("<i8",copy=False).tobytes())
        twin_order.update(draw_twins(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model(a.arm)
    coverage=dict(rows=len(raw),twin_rows=len(twins),twin_parents=a.parents,
                  alias_by_operation=alias_counts, alias_by_subtraction_side=side_counts, twin_prompt_edits=text_edits,depth_hist=dict(Counter(str(r["depth"]) for r in raw)),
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
             lexical_context_arm="local for both", sampler_formula="exact V55 full-text uniform draw + 4 synthetic twin groups",
             twin_batch_size=TWIN_BATCH,twin_margin=TWIN_MARGIN,twin_weight=TWIN_WEIGHT,
             twin_order_sha256=twin_order.hexdigest(), twin_canonical_sha256=_sha(_json(canonical)),
             twin_input_sha256=_sha(_json([r["prompt"] for r in twins])),
             twin_targets_sha256=_sha(_json([_row(r,supervised=True)[3] for r in twins])),
             twin_source_sha256=_sha(Path(twin_data.__file__).read_bytes()),
             v61_source_sha256=_sha(Path(old_twins.__file__).read_bytes()),
             v61_trainer_sha256=_sha(Path(__file__).with_name("train_neural_paired_final_goal_v61.py").read_bytes()),
             ordered_v61_physical_labels_sha256=_sha(_json(comparable)),
             twin_provenance="original synthetic, alias family crossed with every operation; exact V61 positions/prefix/actions",
             objective="mean authentic+synthetic per-example conventional CE; symmetric twin margin only active",
             v58_lexical_sha256=_sha(Path(__file__).with_name("neural_final_action_local_v58.py").read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_paired_final_goal_v61.py").read_bytes()),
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
        x,y=collate([raw[i] for i in draw(step)]+[twins[i] for i in draw_twins(step)],
                    arm="full",supervised=True)
        out=model(**x)
        n=x["num_mask"]
        a_ce,counts=action_loss({k:v[:BATCH] for k,v in out.items()},y[:BATCH],n[:BATCH])
        twin_out={k:v[BATCH:] for k,v in out.items()}
        twin_gold=y[BATCH:];twin_num=n[BATCH:]
        t_ce,t_counts=action_loss(twin_out,twin_gold,twin_num)
        extra,contrast=paired_pointer_loss(twin_out,twin_gold[:,0],twin_num,
                                          pairs=None,margin=TWIN_MARGIN,weight=TWIN_WEIGHT,arm=a.arm)
        loss=(BATCH*a_ce+TWIN_BATCH*t_ce)/(BATCH+TWIN_BATCH)+extra
        if not torch.isfinite(loss):
            raise ValueError("nonfinite final action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),authentic_ce=float(a_ce.detach()),
                                twin_supervised_ce=float(t_ce.detach()),twins=t_counts,
                                twin_rank_obj=float(extra.detach()),twin_contrast=contrast,
                                cpu=nc-tc,wall=nw-tw,**counts))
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
    p.add_argument("--parents",type=int,default=216)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650 or a.parents!=216:
        p.error("bounded final-action diagnostic")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
