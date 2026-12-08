"""V99 shared raw text model for learned eligibility, min/max intent, and direct selection."""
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
from portable_optimizer import dump,public_model,restore
from train_neural_transfer_story import _json,_sha

SCHEMA="vm-neural-text-digit-selection-v99"
ARMS=("active",)
BATCH=24


def gold_targets(rows,mask):
    """Offline generator targets only; numeric values never enter this function."""
    if type(mask) is not torch.Tensor or mask.dtype!=torch.bool or mask.ndim!=2 or len(rows)!=len(mask):
        raise ValueError("bad V99 numeral mask")
    eligible=torch.zeros_like(mask)
    intents=[]; answers=[]
    for i,row in enumerate(rows):
        x,y,a=row["eligible"],row["intent"],row["answer_index"]
        n=int(mask[i].sum())
        if (not bool(mask[i,:n].all()) or len(x)!=n or any(type(p) is not bool for p in x)
                or not 2<=sum(x)<n or type(y) is not int or y not in (0,1)
                or type(a) is not int or not 0<=a<n or not x[a]):
            raise ValueError("inconsistent supervised physical eligibility/intent")
        eligible[i,:n]=torch.tensor(x,dtype=torch.bool)
        intents.append(y); answers.append(a)
    return eligible,torch.tensor(intents,dtype=torch.long),torch.tensor(answers,dtype=torch.long)


def objective(out,targets,mask):
    eligible,intent,answer=targets
    e,i,d=(out[k] for k in ("eligible_logits","intent_logits","direct_logits"))
    if e.shape!=mask.shape or d.shape!=mask.shape or i.shape!=(len(mask),2):
        raise ValueError("bad V99 head shapes")
    e_loss=F.binary_cross_entropy_with_logits(e[mask],eligible[mask].to(dtype=e.dtype))
    i_loss=F.cross_entropy(i,intent)
    d=d.masked_fill(~mask,-torch.inf)
    d_loss=F.cross_entropy(d,answer)
    return e_loss+i_loss+d_loss,dict(
        eligibility_bce=float(e_loss.detach()),intent_ce=float(i_loss.detach()),direct_ce=float(d_loss.detach()),
        eligibility_correct=int((e[mask].ge(0)==eligible[mask]).sum()),visible_numerals=int(mask.sum()),
        exact_eligibility=int(((e.ge(0)==eligible)|~mask).all(-1).sum()),
        intent_correct=int(i.argmax(-1).eq(intent).sum()),direct_correct=int(d.argmax(-1).eq(answer).sum()),
        rows=len(mask))


def load_model(path):
    from neural_text_digit_selection_v99 import Model

    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS or cfg.get("score_path")!="shared-hybrid-and-direct":
        raise ValueError("invalid V99 text-digit selection checkpoint")
    model=Model()
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row):
    from neural_text_digit_selection_v99 import collate
    x=collate([row["prompt"] if isinstance(row,dict) else row])
    out=model(**x)
    mask=x["num_mask"][0]
    e,i,d=out["eligible_logits"][0,mask],out["intent_logits"][0],out["direct_logits"][0,mask]
    if not bool(mask.any()):
        raise ValueError("no physical numeral")
    return dict(eligible_logits=e.tolist(),intent_logits=i.tolist(),direct_logits=d.tolist(),
                eligible_indices=e.ge(0).nonzero().flatten().tolist(),intent=int(i.argmax()),
                direct_index=int(d.argmax()))


def fit(a):
    from neural_text_digit_selection_v99 import Model,collate,number_strings
    import vm_text_digit_selection_data_v99 as data

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    data_hash=sha256()
    widths,intent_counts=Counter(),Counter()
    def get(step):
        rows=data.batch(a.seed,step,BATCH)
        if not isinstance(rows,list) or len(rows)!=BATCH:
            raise ValueError("invalid V99 generated TRAIN batch")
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
        data_hash.update(_json(rows))
    torch.manual_seed(a.seed)
    model=Model()
    counts=dict(raw_digit_widths=dict(widths),goal_intent_counts=dict(intent_counts),train_rows=BATCH*a.steps)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,score_path="shared-hybrid-and-direct",teacher_forcing=False,
             protocol="original synthetic TRAIN only; 1–3 raw digits; BCE eligibility + CE intent + CE direct physical answer",
             coverage=counts,data_sha256=data_hash.hexdigest(),
             data_code_sha256=_sha(Path(data.__file__).read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_text_digit_selection_v99.py").read_bytes()),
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
            raise ValueError("changed V99 resume contract")
        model.load_state_dict(packet["model"],strict=True)
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        if [r["step"] for r in history]!=checkpoints(start,terminal=start==a.steps):
            raise ValueError("missing saved V99 update")
    elif any(v.exists() for v in (native,weights,portable)):
        raise FileExistsError("existing V99 fit artifacts")
    cpu_previous=sum(h["cpu"] for h in history)
    wall_previous=sum(h["wall"] for h in history)
    c0,w0=cpu0,wall0
    saves=set(checkpoints(a.steps,terminal=True))
    for step in range(start+1,a.steps+1):
        rows=get(step)
        x=collate([r["prompt"] for r in rows])
        y=gold_targets(rows,x["num_mask"])
        loss,m=objective(model(**x),y,x["num_mask"])
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite V99 supervised loss")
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
        raise RuntimeError("incomplete native V99 checkpoint schedule")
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


def checkpoints(step,*,terminal):
    return sorted(set(range(100,step+1,100))|({step} if terminal else set()))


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
        p.error("bounded V99 fit: 1–700 updates")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
