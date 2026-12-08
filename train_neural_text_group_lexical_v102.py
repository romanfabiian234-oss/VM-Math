"""V102 matched aligned versus permuted lexical-link features; no paired auxiliary."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import dump,public_model,restore
from train_neural_transfer_story import _json,_sha
from train_neural_text_digit_selection_v99 import BATCH,gold_targets,objective,checkpoints

SCHEMA="vm-neural-text-group-lexical-v102"
ARMS=("active","control")
V99_CODE="36bdb1f19056fb1e2dadc205e4344cf6a4e98d0b776e6563e4846c8e820cc2c6"
V99_ARCH="b6f850d6674717068ded9458f1bec5feeb044df004b3fe8df1b8f59ee39f43fe"
V101_DATA="6593a54ffc146643272b16cf2dd4c8f43c84e108ea9312ddc15e021c3228b922"
V101_ORDER_600={37:"6f46350d93c2f068b1218a76dfdacc02386743f37febf720569c92d1beea253c",
               83:"b9ba18ed8e469f028dfe49b569eabaae54ef3d3e4f74bdddcc7eb02a28c37a86"}


def load_model(path):
    from neural_text_group_lexical_v102 import Model

    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS or cfg.get("score_path")!="shared-hybrid-and-direct":
        raise ValueError("invalid V102 text-digit attention checkpoint")
    model=Model(cfg["arm"])
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    from neural_text_group_lexical_v102 import collate

    x=collate([row["prompt"] if isinstance(row,dict) else row],arm=model.arm)
    mask=x["num_mask"][0]
    if not bool(mask.any()):
        raise ValueError("no physical numeral")
    out=model(**x)
    e,i,d=out["eligible_logits"][0,mask],out["intent_logits"][0],out["direct_logits"][0,mask]
    return dict(eligible_logits=e.tolist(),intent_logits=i.tolist(),direct_logits=d.tolist(),
                eligible_indices=e.ge(0).nonzero().flatten().tolist(),intent=int(i.argmax()),
                direct_index=int(d.argmax()))


def fit(a):
    from neural_text_group_lexical_v102 import Model
    from neural_text_group_lexical_v102 import collate
    from neural_text_digit_selection_v99 import number_strings
    import vm_text_digit_group_twins_v101 as data

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    root=Path(__file__).parent
    if (_sha((root/"train_neural_text_digit_selection_v99.py").read_bytes())!=V99_CODE
            or _sha((root/"neural_text_digit_selection_v99.py").read_bytes())!=V99_ARCH
            or _sha(Path(data.__file__).read_bytes())!=V101_DATA):
        raise ValueError("V99 objective, encoder, or supervised generator changed")
    data_hash=sha256()
    widths,intent_counts=Counter(),Counter()
    def get(step):
        rows=data.batch(a.seed,step,BATCH)
        if not isinstance(rows,list) or len(rows)!=BATCH:
            raise ValueError("invalid V102 generated TRAIN batch")
        return rows
    for step in range(1,a.steps+1):
        rows=get(step)
        for r in rows:
            literal=number_strings(r["prompt"])
            if (not 3<=len(literal)<=7 or any(not s.isascii() or not s.isdecimal() or not 1<=len(s)<=3 for s in literal)
                    or [int(s) for s in literal]!=list(r["values"])):
                raise ValueError("V99 labels do not match exact raw physical digit inventory")
            widths.update(str(len(s)) for s in literal)
            intent_counts[str(r["intent"])]+=1
        if len({r["pair_id"] for r in rows})!=BATCH//2:
            raise ValueError("V101 sampled duplicate or missing paired parents")
        for l,r in zip(rows[::2],rows[1::2],strict=True):
            lb,ls,lq=l["prompt"].partition(data.MARKER)
            rb,rs,rq=r["prompt"].partition(data.MARKER)
            if (not ls or not rs or lb!=rb or lq==rq or l["pair_id"]!=r["pair_id"]
                    or l["values"]!=r["values"] or l["intent"]!=r["intent"]
                    or len(l["eligible"])!=len(r["eligible"])
                    or any(i==j for i,j in zip(l["eligible"],r["eligible"],strict=True))):
                raise ValueError("V101 counterfactual labels changed non-group semantics")
        data_hash.update(_json(rows))
    if a.steps==600 and data_hash.hexdigest()!=V101_ORDER_600[a.seed]:
        raise ValueError("exact V101 paired 600-update schedule changed")
    torch.manual_seed(a.seed)
    model=Model(a.arm)
    counts=dict(raw_digit_widths=dict(widths),goal_intent_counts=dict(intent_counts),train_rows=BATCH*a.steps)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,score_path="shared-hybrid-and-direct",teacher_forcing=False,
             protocol="V101 complete paired minibatches with unchanged V99 BCE eligibility + CE intent + CE direct physical answer",
             pair_auxiliary=False,pair_batch_size=BATCH//2, lexical_links="aligned" if a.arm=="active" else "permuted",
             v101_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_text_group_twins_v101.py").read_bytes()),
             coverage=counts,data_sha256=data_hash.hexdigest(),
             data_code_sha256=_sha(Path(data.__file__).read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_text_group_lexical_v102.py").read_bytes()),
             v99_architecture_sha256=_sha(Path(__file__).with_name("neural_text_digit_selection_v99.py").read_bytes()),
             v99_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_text_digit_selection_v99.py").read_bytes()),
             code_sha256=_sha(Path(__file__).read_bytes()),
             initial_sha256=_sha(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())),
             parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    native,weights,portable=(a.out/n for n in ("resume.pt","weights.npz","optimizer.npz"))
    start,history=0,[]
    if a.resume:
        if not native.exists():
            restore(weights,portable,native)
        packet=torch.load(native,map_location="cpu",weights_only=True)
        if packet["contract"]!=cfg or not 0<packet["step"]<=a.steps:
            raise ValueError("changed V102 resume contract")
        model.load_state_dict(packet["model"],strict=True)
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        if [r["step"] for r in history]!=checkpoints(start,terminal=start==a.steps):
            raise ValueError("missing saved V102 update")
    elif any(v.exists() for v in (native,weights,portable)):
        raise FileExistsError("existing V102 fit artifacts")
    cpu_previous=sum(h["cpu"] for h in history)
    wall_previous=sum(h["wall"] for h in history)
    c0,w0=cpu0,wall0
    saves=set(checkpoints(a.steps,terminal=True))
    for step in range(start+1,a.steps+1):
        rows=get(step)
        x=collate([r["prompt"] for r in rows],arm=a.arm)
        y=gold_targets(rows,x["num_mask"])
        loss,m=objective(model(**x),y,x["num_mask"])
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite V102 supervised loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in saves:
            cpu,wall=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),cpu=cpu-c0,wall=wall-w0,**m))
            c0,w0=cpu,wall
            save(native,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
    if [x["step"] for x in history]!=sorted(saves) or not native.is_file():
        raise RuntimeError("incomplete native V102 checkpoint schedule")
    if not weights.exists() or start<a.steps:
        tmp=weights.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
        tmp.replace(weights)
    dest=a.out/"optimizer.pending.npz"
    dest.unlink(missing_ok=True)
    dump(native,weights,dest)
    dest.replace(portable)
    receipt=dict(config=cfg,results=counts,history=history,steps=a.steps,starting_step=start,
                 cpu_seconds=process_time()-cpu0,wall_seconds=perf_counter()-wall0,
                 cumulative_cpu_seconds=cpu_previous+process_time()-cpu0,
                 cumulative_wall_seconds=wall_previous+perf_counter()-wall0,
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for key,p in (("native",native),("weights",weights),("optimizer",portable)):
        receipt[key+"_bytes"]=p.stat().st_size
        receipt[key+"_sha256"]=_sha(p.read_bytes())
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=700:
        p.error("bounded V102 fit: 1–700 updates")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
