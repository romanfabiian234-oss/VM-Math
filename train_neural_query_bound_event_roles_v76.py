"""Matched query-vs-document role binding on original synthetic decision stories.

An oracle supplies the authentic prefix: this is a final-action probe, not a solver."""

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
    BATCH, OPS, _json, _row, _sha, action_loss, tokenize, training_records,
)

from train_neural_final_action_local_v58 import window_receipt

SCHEMA="vm-neural-query-bound-event-roles-v76"
ARMS=("active","detached")
TWIN_BATCH=8
ROLE_WEIGHT=.25
GOAL_WEIGHT=.25

FIXED_TRAIN_SHA256="0a3bc9ad8c8c48c9d1525e3f07ff199cbe2bbac166bfe2139bdd4f7d347b05e2"


def draw_rows(seed,step,count):
    """Exact V55 full-text uniform update schedule for this cohort."""
    return np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,count,BATCH)


def verified_roles(rows,num_mask,gold):
    """Require verified roles, including when the requested final goal is rejected/planned."""
    from neural_query_bound_event_roles_v76 import event_role_targets

    labels=event_role_targets(rows,num_mask)
    requested=[r["goal_role"] for r in rows]
    if (any(type(z) is not int or z not in (0,1,2) for z in requested)
            or not bool(torch.equal(labels[torch.arange(len(rows)),gold[:,0]],
                                    torch.tensor(requested,dtype=torch.long,device=labels.device)))):
        raise ValueError("verified physical final pointer does not carry the requested goal role")
    for k in (0,1,2):
        if not bool((labels.eq(k).sum(-1)==1).all()):
            raise ValueError("each synthetic episode must distinguish one candidate for each role")
    return labels


def query_mask_receipt(rows,*,require_entire_query=False):
    """Reject class collisions hidden by the actual public punctuation boundary."""
    assigned={}
    max_tokens=max_question_tokens=0
    for row in rows:
        words,_,_,start,_=tokenize(row["prompt"])
        full,_,_,_,_=tokenize(row["question"])
        suffix=tuple(words[start:])
        if not suffix or (require_entire_query and list(suffix)!=full):
            raise ValueError("verified goal directive falls outside raw question mask")
        if assigned.setdefault(suffix,row["goal_role"])!=row["goal_role"]:
            raise ValueError("identical visible raw question carries two goal role labels")
        max_tokens=max(max_tokens,len(words))
        max_question_tokens=max(max_question_tokens,len(suffix))
    return dict(distinct_visible_questions=len(assigned),max_tokens=max_tokens,
                max_question_tokens=max_question_tokens,full_query_required=require_entire_query)


def role_losses(rows,out,num_mask,gold):
    """Both contextual arms receive the same two real supervision gradients."""
    from neural_query_bound_event_roles_v76 import event_role_loss,goal_role_targets,goal_role_loss

    roles=verified_roles(rows,num_mask,gold)
    role_ce,role_receipt=event_role_loss(out,roles,num_mask=num_mask,arm="active")
    goal=goal_role_targets(rows)
    goal_ce,goal_receipt=goal_role_loss(out,goal)
    return role_ce,role_receipt,goal_ce,goal_receipt


def load_model(path):
    from neural_query_bound_event_roles_v76 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid V76 final action checkpoint")
    m=Model(cfg["arm"]);m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


def score_row(model,row,*,arm="full"):
    if arm not in ("full",*ARMS):
        raise ValueError("V76 inference always uses full text")
    from neural_query_bound_event_roles_v76 import score_row as scoring
    return scoring(model,row,arm="full")


def fit(a):
    from neural_final_action_local_v58 import LOCAL_RADIUS,LEXICAL_WEIGHT
    from neural_query_bound_event_roles_v76 import Model,collate,ROLE_NAMES
    if a.synthetic_source == "hardened":
        import vm_query_bound_event_data_v76 as twin_data
    else:
        import vm_event_decision_role_data_v73 as twin_data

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
    question_window=query_mask_receipt(twins,require_entire_query=a.synthetic_source=="hardened")
    by_parent={}
    for i,r in enumerate(twins):
        by_parent.setdefault(r["parent"],[]).append(i)
    group_sizes={len(group) for group in by_parent.values()}
    if len(by_parent)!=a.parents or len(group_sizes)!=1:
        raise ValueError("expected complete matched synthetic episode groups")
    group_size=next(iter(group_sizes))
    if group_size<1 or TWIN_BATCH%group_size:
        raise ValueError("synthetic group size must divide batch")
    twin_pairs=np.asarray(list(by_parent.values()),dtype=np.int64)
    roles=Counter()
    canonical=[]
    for j in range(0,len(twins),32):
        block=twins[j:j+32]
        bx,by=collate(block,arm="full",supervised=True)
        labels=verified_roles(block,bx["num_mask"],by)
        for i,k in enumerate(ROLE_NAMES):
            roles[k]+=int(labels.eq(i).sum())
        canonical.extend(labels[row,:int(v.sum())].tolist() for row,v in enumerate(bx["num_mask"]))
    if any(roles[k]<=0 for k in ROLE_NAMES):
        raise ValueError("synthetic TRAIN lacks accepted, rejected or planned roles")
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
        return twin_pairs[rng.choice(len(twin_pairs),TWIN_BATCH//group_size,replace=False)].flatten()

    h,twin_order=sha256(),sha256()
    for j in range(1,a.steps+1):
        h.update(draw(j).astype("<i8",copy=False).tobytes())
        twin_order.update(draw_twins(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model(a.arm)
    coverage=dict(rows=len(raw),synthetic_rows=len(twins),synthetic_parents=a.parents,
                  role_counts=dict(roles),synthetic_group_size=group_size, question_window=question_window,
                  goal_roles={str(k):v for k,v in sorted(Counter(r["goal_role"] for r in twins).items())},depth_hist=dict(Counter(str(r["depth"]) for r in raw)),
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
             lexical_context_arm="local for both", sampler_formula="exact V55 full-text uniform draw + complete synthetic decision groups",
             synthetic_batch_size=TWIN_BATCH,role_weight=ROLE_WEIGHT,goal_weight=GOAL_WEIGHT,
             synthetic_source=a.synthetic_source,
             goal_context="question only" if a.arm=="active" else "all document tokens",
             goal_targets_sha256=_sha(_json([r["goal_role"] for r in twins])),
             synthetic_order_sha256=twin_order.hexdigest(), role_targets_sha256=_sha(_json(canonical)),
             synthetic_input_sha256=_sha(_json([r["prompt"] for r in twins])),
             synthetic_action_targets_sha256=_sha(_json([_row(r,supervised=True)[3] for r in twins])),
             synthetic_generator_sha256=_sha(Path(twin_data.__file__).read_bytes()),
             objective="mean authentic+synthetic conventional CE; .25 candidate-role + .25 goal-role CE active in BOTH arms; context alone differs",
             v58_lexical_sha256=_sha(Path(__file__).with_name("neural_final_action_local_v58.py").read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_query_bound_event_roles_v76.py").read_bytes()),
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
            raise ValueError("changed V76 final action TRAIN contract")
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
        synthetic=[twins[i] for i in draw_twins(step)]
        x,y=collate([raw[i] for i in draw(step)]+synthetic,arm="full",supervised=True)
        out=model(**x)
        n=x["num_mask"]
        a_ce,counts=action_loss({k:v[:BATCH] for k,v in out.items()},y[:BATCH],n[:BATCH])
        twin_out={k:v[BATCH:] for k,v in out.items()}
        twin_gold=y[BATCH:];twin_num=n[BATCH:]
        t_ce,t_counts=action_loss(twin_out,twin_gold,twin_num)
        extra,receipt,goal_ce,goal_receipt=role_losses(synthetic,twin_out,twin_num,twin_gold)
        loss=(BATCH*a_ce+TWIN_BATCH*t_ce)/(BATCH+TWIN_BATCH)+ROLE_WEIGHT*extra+GOAL_WEIGHT*goal_ce
        if not torch.isfinite(loss):
            raise ValueError("nonfinite final action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),authentic_ce=float(a_ce.detach()),
                                synthetic_supervised_ce=float(t_ce.detach()),synthetic=t_counts,
                                role_ce=float(extra.detach()),event_roles=receipt,
                                goal_ce=float(goal_ce.detach()),goal_roles=goal_receipt,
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
    p.add_argument("--steps",type=int,default=450)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--synthetic-source",choices=("hardened","original"),default="hardened")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=450 or not 4<=a.parents<=648:
        p.error("bounded final-action diagnostic")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
