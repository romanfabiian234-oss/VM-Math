"""V97 matched prefix-state versus terminal-only comparison training."""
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

SCHEMA="vm-neural-digit-relation-v97"
ARMS=("active","control")
WIDTHS=(1,2,3)
BATCH=36


def width_at(step):
    if type(step) is not int or step<1:
        raise ValueError("training update numbers are positive")
    return WIDTHS[(step-1)%len(WIDTHS)]


def objective(out,truth,arm):
    """Identical soft rollout; target metadata can affect only supervision."""
    if arm not in ARMS:
        raise ValueError("unknown V97 supervision arm")
    full=out["prefix_logits"]
    terminal=out["logits"]
    valid=out["valid_mask"]
    if (full.ndim!=3 or full.shape[-1]!=3 or full.shape[:2]!=truth.shape
            or full.shape[:2]!=valid.shape or valid.dtype!=torch.bool
            or terminal.shape!=(len(truth),3) or truth.dtype!=torch.long):
        raise ValueError("bad comparison output or prefix labels")
    if (not bool(valid[:,-1].all()) or bool((valid[:,:-1]&~valid[:,1:]).any())
            or not bool(((0<=truth[valid])&(truth[valid]<=2)).all())):
        raise ValueError("invalid right-aligned digit/label mask")
    p=F.cross_entropy(full[valid],truth[valid])
    q=F.cross_entropy(terminal,truth[:,-1])
    picked=terminal.argmax(-1)
    final=truth[:,-1]
    per_class=[dict(correct=int(((final==i)&(picked==i)).sum()),total=int((final==i).sum()))
               for i in range(3)]
    return p if arm=="active" else q,dict(
        prefix_ce=float(p.detach()),terminal_ce=float(q.detach()),
        prefix_correct=int((full[valid].argmax(-1)==truth[valid]).sum()),valid_steps=int(valid.sum()),
        terminal_correct=int((picked==final).sum()),terminal_rows=len(final),terminal_classes=per_class)


def load_model(path):
    from neural_digit_relation_v97 import Model

    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS or cfg.get("soft_recurrent") is not True:
        raise ValueError("invalid V97 digit relation checkpoint")
    model=Model()
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_row(model,row,*,hard=False):
    a,b=row["left"],row["right"]
    if not isinstance(a,(list,tuple)) or not isinstance(b,(list,tuple)) or not 1<=len(a)==len(b)<=256:
        raise ValueError("expected two equal-width MSD-first digit lists, at most 256")
    if any(type(z) is not int or not 0<=z<=9 for xs in (a,b) for z in xs):
        raise ValueError("digits must be exact integers 0..9")
    out=model(torch.tensor([a]),torch.tensor([b]),hard=hard)
    scores=out["logits"][0]
    pred=int(scores.argmax())
    return dict(relation=pred-1,relation_class=pred,scores=scores.tolist(),
                prefix_classes=out["prefix_logits"][0].argmax(-1).tolist(),width=len(a),
                hard=hard,oracle_state=False)


def fit(a):
    from neural_digit_relation_v97 import Model
    import vm_digit_relation_data_v97 as data

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    data_hash=sha256()
    widths=Counter()
    label_counts=Counter()
    def get(step):
        w=width_at(step)
        p,q,t=(np.asarray(v) for v in data.batch(a.seed,step,w,BATCH))
        if (any(x.shape!=(BATCH,w) or x.dtype.kind not in "iu" for x in (p,q,t))
                or any(x.min()<0 or x.max()>cap for x,cap in ((p,9),(q,9),(t,2)))):
            raise ValueError("invalid digit/label TRAIN batch")
        return p,q,t
    for step in range(1,a.steps+1):
        p,q,t=get(step)
        widths[str(width_at(step))]+=1
        final=Counter(map(int,t[:,-1]))
        if dict(final)!={k:BATCH//3 for k in range(3)}:
            raise ValueError("terminal comparison priors are not balanced")
        label_counts.update({str(k):v for k,v in final.items()})
        for d in (p,q,t):
            data_hash.update(d.astype(np.uint8,copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model()
    counts=dict(width_updates=dict(widths),terminal_training_class_counts=dict(label_counts),
                train_rows=BATCH*a.steps)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,soft_recurrent=True,teacher_forcing=False,
             protocol="balanced width1–3 original TRAIN batches, same seed/step in both arms",
             coverage=counts,data_sha256=data_hash.hexdigest(),
             data_code_sha256=_sha(Path(data.__file__).read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_digit_relation_v97.py").read_bytes()),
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
            raise ValueError("changed V97 resume contract")
        model.load_state_dict(packet["model"],strict=True)
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        if [r["step"] for r in history]!=checkpoints(start,terminal=start==a.steps):
            raise ValueError("missing saved V97 update")
    elif any(v.exists() for v in (native,weights,portable)):
        raise FileExistsError("existing V97 fit artifacts")
    cpu_previous=sum(h["cpu"] for h in history)
    wall_previous=sum(h["wall"] for h in history)
    c0,w0=cpu0,wall0
    saves=set(checkpoints(a.steps,terminal=True))
    for step in range(start+1,a.steps+1):
        p,q,t=[torch.tensor(v,dtype=torch.long) for v in get(step)]
        out=model(p,q,hard=False)  # no gold prefix or state is supplied
        loss,m=objective(out,t,a.arm)
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite V97 supervised loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in saves:
            cpu,wall=process_time(),perf_counter()
            history.append(dict(step=step,width=width_at(step),loss=float(loss.detach()),cpu=cpu-c0,wall=wall-w0,**m))
            c0,w0=cpu,wall
            save(native,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
    if [x["step"] for x in history]!=sorted(saves) or not native.is_file():
        raise RuntimeError("incomplete native V97 checkpoint schedule")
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
    if not 1<=a.steps<=900:
        p.error("bounded V97 fit: 1–900 updates")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
