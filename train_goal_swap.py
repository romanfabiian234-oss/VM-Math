"""Matched neural training with/without ranking the real goal over its story twin."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import functional as F

from learned_arithmetic_chain import save
from learned_trace_planner import MENTIONS, loss
from neural_contrast_corpus import pairs
from train_constant_planner import CORE, ConstantFactor, batch, measure, prepare


def lift(row):
    """Translate result slots to the planner with typed constants."""
    words, positions, trace = row
    def refs(slots):
        return tuple(j if j < MENTIONS else j + CORE - MENTIONS for j in slots)
    return words, positions, [(op, refs(l), refs(r)) for op, l, r in trace]


def swapped_scores(output, ops, left, right):
    """Score each question under its own and its neighbor's labels.

    An operation or operand contributes iff the matching twin needs a
    different label at that step. Never penalize shared steps or STOP.
    """
    if len(ops) % 2:
        raise ValueError("expected ordered question pairs")
    neighbor = torch.arange(len(ops),device=ops.device) ^ 1
    other_ops = ops[neighbor]
    both = (ops >= 0) & (ops < 4) & (other_ops >= 0) & (other_ops < 4)
    own, other, n = 0, 0, 0
    for logits, gold in zip(output, (F.one_hot(ops.clamp_min(0),5).bool(), left, right), strict=True):
        opposite = gold[neighbor]
        different = both & (gold != opposite).any(-1)
        # Ignore shared or even intersecting alternatives; a label is not
        # a negative if it is already a valid alternative for this question.
        different = different & ~(gold & opposite).any(-1)
        own = own + (logits.masked_fill(~gold,-1e4).logsumexp(-1)*different).sum(-1)
        other = other + (logits.masked_fill(~opposite,-1e4).logsumexp(-1)*different).sum(-1)
        n = n + different.sum(-1)
    return own, other, n


def contrast(output, ops, left, right):
    own, other, n = swapped_scores(output,ops,left,right)
    active = n > 0
    return (F.softplus(1-(own-other)/n.clamp_min(1))*active).sum()/active.sum().clamp_min(1)


@torch.no_grad()
def diagnose(net, grouped):
    net.eval()
    counts={"pairs":len(grouped),"ranked_rows":0,"ranked_both":0,"rows":0}
    for start in range(0,len(grouped),24):
        rows=[lift(r) for p in grouped[start:start+24] for r in p]
        tok,pos,valid,ops,left,right=batch(rows,np.arange(len(rows)))
        own,other,n=swapped_scores(net(tok,pos,valid,ops.shape[1]),ops,left,right)
        good=(own>other)&(n>0)
        counts["ranked_rows"]+=int(good.sum())
        counts["ranked_both"]+=int((good[::2]&good[1::2]).sum())
        counts["rows"]+=len(rows)
    return counts


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    vocab, constants, data=prepare(a.data)
    fit=data["enhanced"]["train"]
    numeric=None
    if a.numeric_source:
        from neural_numeric_variants import corpus
        nv,panels,numeric,_=corpus(a.data)
        if nv!=vocab or len(panels["train"])<200:
            raise ValueError("different vocabulary or insufficient reviewed numeric pairs")
        extra=panels["train"]
        fit_info={"sources":len(extra)}
    else:
        extra,fit_info=pairs(vocab,2800,True,4017,varied=a.varied) if a.paired_every else ([],{})
        extra=[tuple(lift(row) for row in group) for group in extra]
    held, held_info=pairs(vocab,480,False,605733)
    length_sampling=None
    if a.length_curriculum:
        from neural_length_mix import buckets,sample_short,BUCKET_WEIGHTS
        from learned_operation_triplets import OperationTriplets,triplet_loss
        length_sampling=buckets(fit)
        model=OperationTriplets(len(vocab),True,True)
    elif a.link:
        from learned_goal_link import GoalLink
        model=GoalLink(vocab)
    elif a.stop_hazard:
        from learned_stop_hazard import StopHazard
        from learned_joint_operands import joint_loss
        model=StopHazard(len(vocab),a.stop_hazard=="linked")
    else:
        model=ConstantFactor(len(vocab),True)
    base_sha=sha256(a.base.read_bytes()).hexdigest()
    with np.load(a.base,allow_pickle=False) as z:
        first=json.loads(str(z["metadata"]))
        if z["vocab"].tolist()!=vocab or first["constants"]!=[str(q) for q in constants]:
            raise ValueError("base label layout differs")
        old=model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files
                                  if k not in ("vocab","metadata")},strict=not (a.link or a.stop_hazard))
        if a.link and (set(old.missing_keys)!={"local_score.weight","local_key.weight",
                           "query_key.weight","link_scale"} or old.unexpected_keys):
            raise ValueError("base lacks other parameters than the link")
        if a.length_curriculum and (first.get("triplets")!="reconciled" or first.get("triplet_width",96)!=96):
            raise ValueError("course uses the same narrow reconciled base")
        if a.stop_hazard and (first.get("joint_operands")!="strict" or set(old.missing_keys)!=
                         {"length.weight","length.bias","strength"} or old.unexpected_keys):
            raise ValueError("STOP comparison requires the strict joint base and no existing length head")
    opt=torch.optim.AdamW(model.parameters(),lr=.00045)
    arch=dict(arm="enhanced",study="goal_swap",weight=a.weight, seed=a.seed,
              batch=a.batch,version=1,base_sha=base_sha,constants=[str(q) for q in constants],
              pairing_ratio="1/3 updates", train_pair_seed=4017, held_pair_seed=605733)
    if a.paired_every!=3:
        arch["pairing_ratio"]=f"1/{a.paired_every} updates" if a.paired_every else "GSM train only"
    if a.varied:
        arch["training_wording"]="varied"
    if a.link:
        arch["goal_link"]="question"
    if a.length_curriculum:
        arch.update(study="length_curriculum",triplets="reconciled",joint_operands="triplet",
                    length_curriculum=a.length_curriculum,source_length_buckets=[len(z) for z in length_sampling])
        if a.length_curriculum=="short_mix":
            arch["sampling_bucket_weights"]=list(BUCKET_WEIGHTS)
    if a.stop_hazard:
        arch.update(study="stop_hazard",joint_operands="strict",stop_hazard=a.stop_hazard,
                    auxiliary_length_weight=.3)
    if numeric:
        arch.update(study="numeric_variant",numeric_source=a.numeric_source,
                    train_pair_seed=numeric["seed"],numeric_fit_pairs=numeric["fit_pairs"])
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    resume=root/"resume.pt"
    step=0
    history=[]
    if a.resume:
        old=torch.load(resume,weights_only=True,map_location="cpu")
        if old["contract"]!=arch or not 0<old["step"]<a.steps:
            raise ValueError("mismatched or complete resumed run")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        step,history=old["step"],old["history"]
    elif resume.exists():
        raise FileExistsError(resume)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([98213,a.seed,j]))
        use_pairs=bool(a.paired_every and j%a.paired_every==0)
        if use_pairs:
            if numeric:
                slot=int(a.numeric_source=="variant")
                rows=[extra[i][slot] for i in rng.integers(0,len(extra),a.batch)]
            else:
                rows=[row for i in rng.integers(0,len(extra),a.batch//2) for row in extra[i]]
            indices=np.arange(len(rows))
        else:
            rows=fit
            indices=(sample_short(rng,length_sampling,a.batch) if a.length_curriculum=="short_mix"
                     else rng.integers(0,len(fit),a.batch))
        tok,pos,valid,ops,left,right=batch(rows,indices)
        if a.length_curriculum:
            action,_,_,cube=model(tok,pos,valid,ops.shape[1],with_cube=True)
            primary=triplet_loss(action,cube,ops,left,right)
            rank=primary.new_zeros(())
            total=primary
        elif a.stop_hazard:
            action,_,_,joint,dist=model(tok,pos,valid,ops.shape[1],with_joint=True,with_length=True)
            primary=joint_loss(action,joint,ops,left,right)
            rank=primary.new_zeros(())
            aux=F.cross_entropy(dist,((ops>=0)&(ops<4)).sum(-1))
            total=primary+.3*aux
        else:
            output=model(tok,pos,valid,ops.shape[1])
            primary=loss(*output,ops,left,right)
            rank=contrast(output,ops,left,right) if use_pairs and not numeric else primary.new_zeros(())
            total=primary+a.weight*rank
        opt.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            entry=dict(step=j,trace_loss=float(primary.detach()),rank_loss=float(rank.detach()),paired=use_pairs)
            if a.stop_hazard:
                entry.update(length_loss=float(aux.detach()),strength=float(model.strength.detach()))
            history.append(entry)
            save(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=j,contract=arch,history=history))
            print(json.dumps(entry),flush=True)
    elapsed,cycles=time.perf_counter()-wall,time.process_time()-cpu
    paired=diagnose(model,held)
    structural=measure(model,data["enhanced"]["held"])
    weights=root/"weights.npz"
    np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in model.state_dict().items()},
                        metadata=np.asarray(json.dumps(arch,sort_keys=True)),vocab=np.asarray(vocab))
    final=dict(**arch,steps=a.steps,starting_step=step, parameters=sum(t.numel() for t in model.parameters()),
               train_pairs=dict(fit_info),held_pairs=dict(held_info),held_choice=paired,held_structural=structural,
               history=history,numeric_audit=numeric,wall_seconds=elapsed,cpu_seconds=cycles,
               ram_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               weights_sha256=sha256(weights.read_bytes()).hexdigest())
    (root/"result.json").write_text(json.dumps(final,indent=2)+"\n")
    return final


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weight",type=float,choices=(0.,.75),required=True)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--link",action="store_true")
    p.add_argument("--paired-every",type=int,choices=(0,3,6,9),default=3)
    p.add_argument("--numeric-source",choices=("original","variant"))
    p.add_argument("--stop-hazard",choices=("auxiliary","linked"))
    p.add_argument("--length-curriculum",choices=("uniform","short_mix"))
    p.add_argument("--varied",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=8000 or not 1<=a.threads<=6 or not 8<=a.batch<=96 or a.batch%2 or (not a.paired_every and (a.weight or a.varied)):
        p.error("invalid local budget, odd paired batch, or ranking without pairs")
    if a.numeric_source and (a.weight or a.varied or a.link or a.paired_every!=9):
        p.error("numeric comparison locks architecture, every ninth batch, and no ranking")
    if a.stop_hazard and (a.weight or a.paired_every or a.link or a.varied or a.numeric_source):
        p.error("stop comparison requires a strict joint base and natural-only shared training")
    if a.length_curriculum and (a.weight or a.paired_every or a.link or a.varied or a.numeric_source or a.stop_hazard):
        p.error("length curriculum compares only the sampling distribution")
    print(json.dumps(run(a),indent=2))
