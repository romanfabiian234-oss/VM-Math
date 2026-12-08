"""V103 matched alias-question exposure, with identical explicit bridges in both arms."""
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
from train_neural_text_group_lexical_v102 import score_row,V101_ORDER_600

SCHEMA="vm-neural-text-alias-bridges-v103"
ARMS=("active","control")
V99_CODE="36bdb1f19056fb1e2dadc205e4344cf6a4e98d0b776e6563e4846c8e820cc2c6"
V99_ARCH="b6f850d6674717068ded9458f1bec5feeb044df004b3fe8df1b8f59ee39f43fe"
V102_ARCH="8302d55b006d16554e1498033c8f78d3abb03f6045aeaac8c7cdea5b9d281bbe"
ACTION_FIELDS=("id","pair_id","values","eligible","intent","answer_index")


def verify_arms(active,control,original,marker):
    """Ensure the treatment changes question alias, never body or action gold."""
    if len(active)!=BATCH or len(control)!=BATCH or len(original)!=BATCH:
        raise ValueError("invalid V103 paired minibatch size")
    selected=0
    aligned=[]
    for a,b,p in zip(active,control,original,strict=True):
        action=[a[k] for k in ACTION_FIELDS]
        if any([r[k] for k in ACTION_FIELDS]!=action for r in (b,p)):
            raise ValueError("alias exposure changed original supervised action")
        body_a,sa,qa=a["prompt"].partition(marker)
        body_b,sb,qb=b["prompt"].partition(marker)
        if not sa or not sb or body_a!=body_b:
            raise ValueError("matched alias contrast changed the story/bridge body")
        choice=a["alias_bridge_selected"]
        if (type(choice) is not bool or b["alias_bridge_selected"] is not choice
                or b["query_uses_alias"] is not False or a["query_uses_alias"] is not choice
                or (qa!=qb)!=choice):
            raise ValueError("alias assignment disagrees with visible query contrast")
        selected+=int(choice)
        aligned.append(action)
    for ar in (active,control):
        for l,r in zip(ar[::2],ar[1::2],strict=True):
            if l["pair_id"]!=r["pair_id"] or l["alias_bridge_selected"]!=r["alias_bridge_selected"]:
                raise ValueError("alias augmentation split a complete twin")
    if selected!=BATCH//2:
        raise ValueError("expected exactly half of original rows to receive aliased queries")
    return aligned,selected


def load_model(path):
    from neural_text_group_lexical_v102 import Model

    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS or cfg.get("score_path")!="shared-hybrid-and-direct":
        raise ValueError("invalid V103 text-digit attention checkpoint")
    model=Model("active")
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


def fit(a):
    from neural_text_group_lexical_v102 import Model
    from neural_text_group_lexical_v102 import collate
    from neural_text_digit_selection_v99 import number_strings
    import vm_text_digit_group_twins_v101 as original
    import vm_text_digit_alias_bridges_v103 as data

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    root=Path(__file__).parent
    if (_sha((root/"train_neural_text_digit_selection_v99.py").read_bytes())!=V99_CODE
            or _sha((root/"neural_text_digit_selection_v99.py").read_bytes())!=V99_ARCH
            or _sha((root/"neural_text_group_lexical_v102.py").read_bytes())!=V102_ARCH):
        raise ValueError("V99 objective, encoder, or supervised generator changed")
    data_hash,active_hash,control_hash,label_hash,original_hash=(sha256() for _ in range(5))
    widths,intent_counts=Counter(),Counter()
    changed=0
    def get(step):
        return data.batch(a.seed,step,BATCH,arm=a.arm)
    for step in range(1,a.steps+1):
        active=data.batch(a.seed,step,BATCH,arm="active")
        control=data.batch(a.seed,step,BATCH,arm="control")
        baseline=original.batch(a.seed,step,BATCH)
        actions,n=verify_arms(active,control,baseline,original.MARKER)
        changed+=n
        for ar in (active,control):
            for r in ar:
                literal=number_strings(r["prompt"])
                if (not 3<=len(literal)<=7 or any(not s.isascii() or not s.isdecimal() or not 1<=len(s)<=3 for s in literal)
                        or [int(s) for s in literal]!=list(r["values"])):
                    raise ValueError("V103 physical digit inventory changed")
                if ar is active:
                    widths.update(str(len(s)) for s in literal)
                    intent_counts[str(r["intent"])]+=1
        for h,item in ((active_hash,active),(control_hash,control),(label_hash,actions),(original_hash,baseline)):
            h.update(_json(item))
        data_hash.update(_json(active if a.arm=="active" else control))
    if a.steps==600 and original_hash.hexdigest()!=V101_ORDER_600[a.seed]:
        raise ValueError("original V101 schedule changed")
    torch.manual_seed(a.seed)
    model=Model("active")
    counts=dict(raw_digit_widths=dict(widths),goal_intent_counts=dict(intent_counts),train_rows=BATCH*a.steps,active_aliased_rows=changed)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,score_path="shared-hybrid-and-direct",teacher_forcing=False,
             protocol="V101 twins, same declared bridges and truth; active half alias queries, control all literal",
             pair_auxiliary=False,pair_batch_size=BATCH//2,lexical_links="aligned both arms",
             full_active_data_sha256=active_hash.hexdigest(),full_control_data_sha256=control_hash.hexdigest(),
             canonical_labels_sha256=label_hash.hexdigest(),original_v101_draw_sha256=original_hash.hexdigest(),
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
            raise ValueError("changed V103 resume contract")
        model.load_state_dict(packet["model"],strict=True)
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        if [r["step"] for r in history]!=checkpoints(start,terminal=start==a.steps):
            raise ValueError("missing saved V103 update")
    elif any(v.exists() for v in (native,weights,portable)):
        raise FileExistsError("existing V103 fit artifacts")
    cpu_previous=sum(h["cpu"] for h in history)
    wall_previous=sum(h["wall"] for h in history)
    c0,w0=cpu0,wall0
    saves=set(checkpoints(a.steps,terminal=True))
    for step in range(start+1,a.steps+1):
        rows=get(step)
        x=collate([r["prompt"] for r in rows],arm="active")
        y=gold_targets(rows,x["num_mask"])
        loss,m=objective(model(**x),y,x["num_mask"])
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite V103 supervised loss")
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
        raise RuntimeError("incomplete native V103 checkpoint schedule")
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
        p.error("bounded V103 fit: 1–700 updates")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
