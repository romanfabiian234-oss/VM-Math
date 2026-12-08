"""Train matched vs permuted counterfactual abstention margins, on identical rows."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from vm_inverse_language_ranker import (
    SCHEMA, LanguageRanker, build_vocab, collate, encode_row, _hash, _write_json,
)


PAIR_COUNT = 8
ORDINARY_COUNT = 8
MARGIN = .75
WEIGHT = .25
ARMS = ("matched", "permuted")


def prepare_data(path):
    raw = json.loads(path.read_text())
    data = raw["rows"] if isinstance(raw, dict) else raw
    if not isinstance(data, list) or not 2*PAIR_COUNT <= len(data) <= 4000:
        raise ValueError("invalid sealed training corpus size")
    vocab = build_vocab(data)
    dic = {w: i for i, w in enumerate(vocab)}
    rows = []
    group = defaultdict(dict)
    ordinary = []
    for i, r in enumerate(data):
        candidates = r["candidates"]
        if not candidates or candidates[-1] != {"kind": "abstain"}:
            raise ValueError("counterfit requires final abstention sentinel")
        if r.get("gold") == "abstain":
            r = dict(r, gold=len(candidates)-1)
        z = encode_row(r, dic)
        if z[-1] is None:
            raise ValueError("training rows require gold")
        rows.append(z)
        role = r.get("pair_role")
        if role is None:
            ordinary.append(i)
            continue
        parent = r.get("parent")
        if role not in ("positive", "negative") or type(parent) not in (str, int) or parent == "":
            raise ValueError("bad counterfactual pair metadata")
        if (z[-1] == len(candidates)-1) != (role == "negative"):
            raise ValueError("counterfactual role disagrees with gold")
        if role in group[parent]:
            raise ValueError("duplicate parent role")
        group[parent][role] = i
    if len(group) < PAIR_COUNT or any(len(z) != 2 for z in group.values()) or not ordinary:
        raise ValueError("need eight complete distinct parents plus ordinary rows")
    pairs = [(z["positive"], z["negative"]) for z in group.values()]
    return vocab, rows, pairs, ordinary


def _support_margin(scores, valid, gold, arm, rotation):
    p = torch.arange(PAIR_COUNT, device=scores.device)
    n = p+PAIR_COUNT
    sentinel = valid.sum(dim=1)-1
    delta_positive = scores[p,gold[p]]-scores[p,sentinel[p]]
    eligible_formula = valid[n] & (torch.arange(scores.shape[1],device=scores.device)[None,:]<sentinel[n,None])
    if not bool(eligible_formula.any(dim=1).all()):
        raise ValueError("every negative must have a competitive formula")
    best_negative = scores[n].masked_fill(~eligible_formula,-torch.inf).amax(dim=1)
    delta_negative = best_negative-scores[n,sentinel[n]]
    per_pair = delta_positive-(delta_negative.roll(rotation) if arm=="permuted" else delta_negative)
    return F.softplus(MARGIN-per_pair).mean(), per_pair, delta_positive, delta_negative


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    vocab, rows, pairs, ordinary = prepare_data(a.data)
    torch.manual_seed(a.seed)
    model = LanguageRanker(len(vocab))
    cfg = dict(schema=SCHEMA, experiment="counterfactual_margin_v1", arm=a.arm, seed=a.seed,
               steps=a.steps, threads=a.threads, lr=.004, weight_decay=.01, batch_size=24,
               margin=MARGIN, margin_weight=WEIGHT, batch_pair_count=PAIR_COUNT,
               batch_ordinary_count=ORDINARY_COUNT, fit_pairs=len(pairs), ordinary_rows=len(ordinary),
               rows=len(rows), data_sha256=_hash(a.data), code_sha256=_hash(Path(__file__)),
               ranker_sha256=_hash(Path(__file__).with_name("vm_inverse_language_ranker.py")),
               vocab_sha256=sha256(json.dumps(vocab,separators=(",",":")).encode()).hexdigest(),
               initialization_sha256=sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest(),
               parameters=sum(t.numel() for t in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint = a.out/"resume.pt"
    if a.resume:
        z = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if z["contract"] != cfg or not 0 < z["step"] <= a.steps:
            raise ValueError("changed counterfit checkpoint contract")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["optimizer"])
        old,hist = z["step"],z["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        old,hist = 0,[]
    resume_cpu = sum(x["segment_cpu"] for x in hist)
    resume_wall = sum(x["segment_wall"] for x in hist)
    clock_cpu,clock_wall = cpu0,wall0
    for j in range(old+1,a.steps+1):
        rng = np.random.default_rng(np.random.SeedSequence([60342711,a.seed,j]))
        indices = [pairs[int(k)] for k in rng.choice(len(pairs),PAIR_COUNT,replace=False)]
        batch = [i for i,_ in indices]+[i for _,i in indices]+rng.choice(ordinary,ORDINARY_COUNT).tolist()
        rotation = int(rng.integers(1,PAIR_COUNT))
        x = collate([rows[k] for k in batch])
        scores = model(*x[:-1])
        ce = F.cross_entropy(scores,x[-1])
        contrast,delta,pos,neg = _support_margin(scores,x[-2],x[-1],a.arm,rotation)
        loss = ce+WEIGHT*contrast
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            cpu,wall=process_time(),perf_counter()
            correct = scores.detach().argmax(-1)==x[-1]
            hist.append(dict(step=j,cross_entropy=float(ce.detach()),margin_loss=float(contrast.detach()),
                             correct=int(correct.sum()),count=len(scores),
                             pair_comparisons=int((delta.detach()>=MARGIN).sum()),
                             true_pair_resolution=int(((pos.detach()>0)&(neg.detach()<0)).sum()),
                             segment_cpu=cpu-clock_cpu,segment_wall=wall-clock_wall))
            save(checkpoint,dict(step=j,contract=cfg,model=model.state_dict(),optimizer=opt.state_dict(),history=hist))
            print(json.dumps(hist[-1],allow_nan=False),flush=True)
            clock_cpu,clock_wall=cpu,wall
    weights=a.out/"weights.npz"
    with weights.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(vocab),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    weights.with_suffix(".tmp").replace(weights)
    result=dict(config=cfg,steps=a.steps,starting_step=old,history=hist,
                results=dict(train_rows=len(rows),train_pairs=len(pairs),ordinary_rows=len(ordinary)),
                weights_sha256=_hash(weights),cpu_seconds=resume_cpu+process_time()-cpu0,
                wall_seconds=resume_wall+perf_counter()-wall0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    _write_json(a.out/"result.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",choices=(1,2),type=int,default=1)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650 or not 0<=a.seed<2**31:
        p.error("bounded local fit only")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
