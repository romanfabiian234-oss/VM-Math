"""Matched V55 sampling comparison on fixed disjoint official TRAIN.

Both arms have full text and the same correct oracle prefix. Only the
sampling schedule changes. This remains a conditional action diagnostic.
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
    BATCH, OPS, Model, _json, _row, _sha, action_loss, collate, score_row as _score_row, training_records,
)

SCHEMA="vm-neural-final-action-balanced-v57"
ARMS=("uniform","balanced")
FIXED_TRAIN_SHA256="0a3bc9ad8c8c48c9d1525e3f07ff199cbe2bbac166bfe2139bdd4f7d347b05e2"
SMOOTH=5.
EXPONENT=.5
CLIP=(.5,2.)


def _group(record):
    op=record["operation"]
    if op not in OPS or type(record["prefix_is_left"]) is not bool:
        raise ValueError("invalid operation or orientation at sampler")
    return (op,int(record["prefix_is_left"]) if op=="sub" else -1)


def _width_group(n):
    return 2 if n<=2 else (4 if n<=4 else 5)


def _rank(index,n):
    return "first" if index==0 else ("last" if index==n-1 else "interior")


def build_sampler(records):
    """Return fixed group probabilities and stats using training labels only.

    Keep exact V55 per-slot operation and subtraction orientation. Within that
    group, drop singleton inventories, preserve eligible width-bin shares and
    tilt first/interior/last using clipped square-root inverse propensity with
    +5 smoothing and no mass on empty strata.
    """
    if not records:
        raise ValueError("empty TRAIN corpus for sampler")
    group=[_group(r) for r in records]
    universe=Counter(group)
    support={}
    rank_counts={}
    widths=[]
    for i,r in enumerate(records):
        _,num,_,tf=_row(r,supervised=True)
        n=len(num)
        widths.append(n)
        if n<2:
            continue
        key=(group[i],_width_group(n))
        label=_rank(tf[0],n)
        support.setdefault(key,[]).append(i)
        rank_counts.setdefault(key,Counter())[label]+=1
    condition={}
    totals=np.zeros(len(records),dtype=np.float64)
    strata=[]
    distance_old,distance_new=0.,0.
    for g in sorted(universe):
        rows,prob=[],[]
        eligible=sum(len(ix) for (gg,w),ix in support.items() if gg==g)
        if not eligible:
            raise ValueError(f"no informative rows in required TRAIN stratum {g!r}")
        for (gg,w),ix in sorted(support.items()):
            if gg!=g:
                continue
            counts=rank_counts[gg,w]
            target=len(ix)/len(counts)
            local=np.asarray([
                ((target+SMOOTH)/(counts[_rank(records[i]["final_number_index"],widths[i])]+SMOOTH))**EXPONENT
                for i in ix
            ],dtype=np.float64)
            local=np.clip(local,*CLIP);local/=local.sum()
            mass=len(ix)/eligible
            rows.extend(ix);prob.extend((mass*local).tolist())
            rank_mass={r:float(sum(local[k] for k,i in enumerate(ix)
                                    if _rank(records[i]["final_number_index"],widths[i])==r))
                       for r in sorted(counts)}
            global_mass=mass*universe[g]/len(records)
            ideal=1./len(counts)
            distance_old+=global_mass*sum(abs(counts[r]/len(ix)-ideal) for r in counts)
            distance_new+=global_mass*sum(abs(rank_mass[r]-ideal) for r in counts)
            strata.append(dict(op=g[0],subtraction_prefix_left=None if g[1]<0 else bool(g[1]),width_bin=w,
                               count=len(ix),group_width_mass=mass,rank_counts=dict(sorted(counts.items())),
                               balanced_rank_mass=rank_mass))
        pr=np.asarray(prob); pr/=pr.sum()
        idx=np.asarray(rows,dtype=np.int64)
        totals[idx]=pr*universe[g]/len(records)
        condition[g]=(idx,pr)
    if not np.isclose(totals.sum(),1):
        raise ValueError("invalid sampler marginal total")
    stats=dict(rows=len(records), informative_rows=int((totals>0).sum()),
               singleton_rows=sum(n==1 for n in widths), active_ess=float(1./np.square(totals).sum()),
               uniform_ess=len(records), probability_max=float(totals.max()),
               conditional_rank_l1_before=distance_old, conditional_rank_l1_after=distance_new,
               max_probability_relative_uniform=float(totals.max()*len(records)), strata=strata,
               group_counts=[dict(op=g[0],subtraction_prefix_left=None if g[1]<0 else bool(g[1]),count=universe[g])
                             for g in sorted(universe)],
               probabilities_sha256=_sha(totals.astype("<f8",copy=False).tobytes()))
    return group,condition,stats


def draw_rows(arm,seed,step,group,condition):
    if arm not in ARMS:
        raise ValueError("unknown sampler arm")
    base=np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,len(group),BATCH)
    if arm=="uniform":
        return base
    rng=np.random.default_rng(np.random.SeedSequence([552112,seed,step]))
    changed=[]
    for original in base:
        idx,pr=condition[group[original]]
        changed.append(rng.choice(idx,p=pr))
    return np.asarray(changed,dtype=np.int64)


def load_model(path):
    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid V57 final action checkpoint")
    m=Model();m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


def score_row(model,row,*,arm="full"):
    if arm not in ("full",*ARMS):
        raise ValueError("V57 inference always uses full text")
    return _score_row(model,row,arm="full")


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0,w0=process_time(),perf_counter()
    raw,corpus=training_records(a.source,disjoint_prior_train=True)
    if len(raw)!=429 or _sha(_json(raw))!=FIXED_TRAIN_SHA256 or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("insufficient or duplicated official TRAIN examples")
    checked=[_row(r,supervised=True) for r in raw]
    if set(r[3][1] for r in checked)!=set(range(len(OPS))):
        raise ValueError("TRAIN cohort lacks an operation class")
    groups,condition,sampler=build_sampler(raw)
    def draw(step):
        return draw_rows(a.arm,a.seed,step,groups,condition)
    h, baseline_order, strata_order=sha256(),sha256(),sha256()
    visited=Counter()
    sampled_singletons=0
    realized_rank=Counter()
    for j in range(1,a.steps+1):
        indices=draw(j)
        base=draw_rows("uniform",a.seed,j,groups,condition)
        strata=[groups[i] for i in indices]
        if strata!=[groups[i] for i in base]:
            raise ValueError("operation/orientation schedule changed")
        h.update(indices.astype("<i8",copy=False).tobytes())
        baseline_order.update(base.astype("<i8",copy=False).tobytes())
        strata_order.update(_json(strata))
        visited.update(indices.tolist())
        sampled_singletons+=sum(len(checked[i][1])==1 for i in indices)
        realized_rank.update("singleton" if len(checked[i][1])==1 else
                             _rank(raw[i]["final_number_index"],len(checked[i][1])) for i in indices)
    sampler.update(sampled_unique=len(visited),sampled_singletons=sampled_singletons,
                   sampled_relative_positions=dict(sorted(realized_rank.items())),
                   empirical_ess=float((a.steps*BATCH)**2/sum(n*n for n in visited.values())))
    torch.manual_seed(a.seed)
    model=Model()
    coverage=dict(rows=len(raw),depth_hist=dict(Counter(str(r["depth"]) for r in raw)),
                  operation_hist=dict(Counter(r["operation"] for r in raw)),
                  known_prefix_left=sum(r["prefix_is_left"] for r in raw),
                  known_prefix_right=sum(not r["prefix_is_left"] for r in raw),
                  physical_alternative_occurrences=sum(len(r[1])-1 for r in checked))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,oracle_prefix_diagnostic=True,
             split="official TRAIN only; never load held in fitting or selection",coverage=coverage,
             disjoint_prior_train=True, model_arm="full", sampler=sampler,
             baseline_order_sha256=baseline_order.hexdigest(),group_schedule_sha256=strata_order.hexdigest(),
             sampler_formula="V55 op/side schedule exact, drop singletons, preserve eligible width shares, smoothed clipped sqrt inverse rank",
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
            raise ValueError("changed final action TRAIN contract")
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
