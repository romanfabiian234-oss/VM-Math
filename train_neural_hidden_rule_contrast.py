"""Matched evidence-switch margins from verified hidden-rule TRAIN pairs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_neural_hidden_rule import SCHEMA, collate,encode_row,load_model
from vm_hidden_rule_induction_data import training_rows,version_outputs


RECIPE="vm-hidden-rule-one-evidence-contrast-v1"
FAMILIES=("one_evidence_flip","conflict_evidence")
COMMON={"unique":18,"ambiguous":5,"contradictory":1}
PAIRS_PER_FAMILY=4
MIN_PAIRS=32
MARGIN=.75
WEIGHT=.25
PARENTS=256


def _json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(raw):
    return sha256(raw).hexdigest()


def _demo_map(row):
    d={tuple(inp):y for inp,y in row["demos"]}
    if len(d)!=len(row["demos"]):
        raise ValueError("repeated input in focus packet")
    return d


def select_pairs(raw):
    """Data-only exact proof on existing TRAIN pairs; no holdout inputs."""
    groups={}
    for r in raw:
        groups.setdefault(r["parent"],[]).append(r)
    if len(groups)!=PARENTS or any(len(v)!=2 for v in groups.values()):
        raise ValueError("unexpected original paired TRAIN inventory")
    out={k:[] for k in FAMILIES}
    counts=Counter()
    for _,(l,r) in groups.items():
        if l["family"]!=r["family"]:
            raise ValueError("mismatched TRAIN siblings")
        family=l["family"]
        if family not in out:
            continue
        a,b=_demo_map(l),_demo_map(r)
        cats={l["status"],r["status"]}
        required={"unique"} if family==FAMILIES[0] else {"unique","contradictory"}
        if (l["query"]!=r["query"] or set(a)!=set(b) or sum(a[k]!=b[k] for k in a)!=1
                or cats!=required or l["answer"]==r["answer"]):
            counts["not_single_edit_or_not_contrast"]+=1
            continue
        for row in (l,r):
            observed=version_outputs(row["demos"],row["query"])
            want=() if row["status"]=="contradictory" else (row["answer"],)
            if observed!=want:
                raise ValueError("focus sibling disagrees with exact TRAIN version-space")
        out[family].append((l,r))
    proof=dict(gate=all(len(v)>=MIN_PAIRS for v in out.values()),counts={k:len(v) for k,v in out.items()},
               minimum_pairs_per_family=MIN_PAIRS,excluded=dict(counts),
               focus_sha256=_sha(_json(out)),focus_pairs_per_family=PAIRS_PER_FAMILY,
               common_rows_per_status=COMMON)
    return out,proof


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    model,base=load_model(a.weights)
    if (base.get("schema")!=SCHEMA or base.get("arm")!="full" or base.get("seed")!=a.seed
            or base.get("repair") or base.get("recipe") or base.get("coverage",{}).get("parents")!=PARENTS):
        raise ValueError("expected matching unmodified hidden-rule FULL weights")
    raw=training_rows(a.seed,parents=PARENTS)
    if _sha(_json(raw))!=base["data_sha256"]:
        raise ValueError("warm-start TRAIN corpus has changed")
    pairs,proof=select_pairs(raw)
    a.out.mkdir(parents=True,exist_ok=True)
    if not proof["gate"]:
        res=dict(status="blocked",reason="insufficient_one_edit_focus_pairs",
                 config=dict(schema=SCHEMA,arm="full",recipe=RECIPE,contrast_arm=a.arm,seed=a.seed),
                 results=proof,weights_sha256=None,cpu_seconds=process_time()-cpu)
        emit(a.out/"result.json",res)
        return res
    common={k:[encode_row(r,supervised=True) for r in raw if r["status"]==k] for k in COMMON}
    focus={k:[tuple(encode_row(r,supervised=True) for r in z) for z in v] for k,v in pairs.items()}

    def draw(step):
        rng=np.random.default_rng(np.random.SeedSequence([3120071,a.seed,step]))
        return ([rng.integers(0,len(common[k]),COMMON[k]) for k in COMMON],
                [rng.integers(0,len(focus[k]),PAIRS_PER_FAMILY) for k in FAMILIES])

    order=sha256()
    for j in range(1,a.steps+1):
        for x in sum(draw(j),[]):
            order.update(x.astype("<i8",copy=False).tobytes())
    cfg=dict(schema=SCHEMA,arm="full",recipe=RECIPE,contrast_arm=a.arm,seed=a.seed,steps=a.steps,
             threads=a.threads,lr=.0015,weight_decay=.01,batch_size=40,margin=MARGIN,margin_weight=WEIGHT,
             common_rows_per_status=COMMON,focus_pairs_per_family=PAIRS_PER_FAMILY,values=base["values"],
             data_sha256=base["data_sha256"],base_weights_sha256=_sha(a.weights.read_bytes()),
             base_config_sha256=_sha(_json(base)),focus_sha256=proof["focus_sha256"],
             order_sha256=order.hexdigest(),code_sha256=_sha(Path(__file__).read_bytes()),
             source_hashes={k:_sha(Path(__file__).with_name(k).read_bytes()) for k in
                            ("train_neural_hidden_rule.py","vm_hidden_rule_induction_data.py")},
             initial_sha256=_sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())),
             parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed hidden-rule contrast checkpoint contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if cp.exists():
            raise FileExistsError(cp)
        old,h=0,[]
    prior_c=sum(x["segment_cpu"] for x in h)
    prior_w=sum(x["segment_wall"] for x in h)
    c0,w0=cpu,wall
    ordinary_count=sum(COMMON.values())
    model.train()
    for j in range(old+1,a.steps+1):
        ordinary,focused=draw(j)
        rows=[common[k][i] for k,ls in zip(COMMON,ordinary,strict=True) for i in ls]
        rows.extend(row for k,ls in zip(FAMILIES,focused,strict=True) for i in ls for row in focus[k][i])
        b=collate(rows)
        logits=model(*b[:-1])
        y=b[-1]
        ce=F.cross_entropy(logits,y)
        x,s=logits[ordinary_count:],y[ordinary_count:]
        right=s.reshape(-1,2).flip(-1).flatten()
        gap=x.gather(1,s[:,None]).squeeze(1)-x.gather(1,right[:,None]).squeeze(1)
        margin=F.softplus(MARGIN-gap).mean()
        loss=ce+WEIGHT*(margin if a.arm=="contrast" else margin.detach())
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%45==0 or j==a.steps:
            now_c,now_w=process_time(),perf_counter()
            hit=(logits.argmax(-1)==y)[ordinary_count:]
            h.append(dict(step=j,ce=float(ce.detach()),contrast_loss=float(margin.detach()),
                          full_focus_pairs=int(hit.reshape(-1,2).all(-1).sum()),
                          focus_exact=int(hit.sum()),segment_cpu=now_c-c0,segment_wall=now_w-w0))
            save(cp,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),history=h,contract=cfg))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            c0,w0=now_c,now_w
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    out=dict(status="fitted",config=cfg,results=proof,steps=a.steps,starting_step=old,history=h,
             weights_sha256=_sha(w.read_bytes()),cpu_seconds=prior_c+process_time()-cpu,
             wall_seconds=prior_w+perf_counter()-wall,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    emit(a.out/"result.json",out)
    return out


def emit(path,out):
    p=path.with_suffix(".tmp")
    p.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    p.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=("contrast","paired"),required=True)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=180:
        p.error("bounded hidden-rule focus fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
