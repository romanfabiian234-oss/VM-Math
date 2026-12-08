"""V94 budget continuation of the exact V90 active checkpoint; TRAIN only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import tempfile
from time import perf_counter,process_time

import numpy as np
import torch

from learned_arithmetic_chain import save
from portable_optimizer import dump,public_model,restore
from train_neural_transfer_story import _json,_sha
from train_neural_grounded_dag_v79 import BATCH,PIN,coverage,draw
from train_neural_dag_joint_pointers_v90 import SCHEMA as PARENT_SCHEMA,objective,score_row

SCHEMA="vm-neural-dag-budget-v94"
PARENT_STEP=450
PARENT_RECEIPTS={
    37:"4a5dbe2f0899172ea78a103bf27c267c37c6646a98ad29befa398b5729720bbf",
    83:"65e2ce28e146e03bb6ce9c8d708e19f043f56f384f6413ee1bfe8c488a7cda99",
}
ARTIFACTS={"native":"resume.pt","weights":"weights.npz","optimizer":"optimizer.npz"}


def exact_equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(exact_equal(v,b[k]) for k,v in a.items())
    if type(a) is not type(b):
        return False
    if isinstance(a,torch.Tensor):
        return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(exact_equal(v,w) for v,w in zip(a,b))
    return a==b


def extension_schedule(last,*,terminal):
    if last<PARENT_STEP:
        raise ValueError("cannot precede the inherited V90 terminal update")
    steps=set(range(500,last+1,100))
    if terminal and last>PARENT_STEP:
        steps.add(last)
    return sorted(steps)


def verified_parent(directory,seed,*,artifact_workdir=None):
    directory=Path(directory)
    blob=(directory/"result.json").read_bytes()
    if _sha(blob)!=PARENT_RECEIPTS[seed]:
        raise ValueError("parent receipt is not the pinned actual V90 active fit")
    receipt=json.loads(blob)
    c=receipt["config"]
    if (c.get("schema")!=PARENT_SCHEMA or c.get("seed")!=seed or c.get("arm")!="active"
            or c.get("model_arm")!="active" or c.get("steps")!=PARENT_STEP or receipt["steps"]!=PARENT_STEP
            or c.get("source_sha256")!=PIN or c.get("allow_same_ref") is not True
            or c.get("teacher_forcing") is not False or c.get("oracle_prefix") is not False
            or c.get("arithmetic_in_forward") is not False or c.get("batch_size")!=BATCH
            or c.get("threads")!=1 or c.get("parameters")!=84662):
        raise ValueError("unexpected V90 active lineage")
    for key,name in ARTIFACTS.items():
        p=directory/name
        if p.stat().st_size!=receipt[key+"_bytes"] or _sha(p.read_bytes())!=receipt[key+"_sha256"]:
            raise ValueError(f"parent artifact is not the receipt's exact {key}")
    native=torch.load(directory/"resume.pt",map_location="cpu",weights_only=True)
    if (native["step"]!=PARENT_STEP or native["contract"]!=c or native["history"]!=receipt["history"]
            or [h["step"] for h in native["history"]]!=[100,200,300,400,450]):
        raise ValueError("bad inherited V90 checkpoint schedule or contract")
    # Byte-level receipts plus actual comparison of all moments and CPU RNG.
    with tempfile.TemporaryDirectory(prefix="v94-verify-",dir=artifact_workdir) as temp:
        copy=Path(temp)/"parent.pt"
        restore(directory/"weights.npz",directory/"optimizer.npz",copy)
        portable=torch.load(copy,map_location="cpu",weights_only=True)
        if not exact_equal(native,portable):
            raise ValueError("V90 native and portable continuation disagree")
    return native,receipt


def load_model(path):
    from neural_dag_joint_pointers_v90 import Model

    weights,cfg=public_model(Path(path))
    if (cfg.get("schema")!=SCHEMA or cfg.get("arm")!="active" or cfg.get("allow_same_ref") is not True
            or cfg.get("parent_step")!=PARENT_STEP or cfg.get("parent_receipt_sha256")!=PARENT_RECEIPTS.get(cfg.get("seed"))):
        raise ValueError("invalid V94 continuation checkpoint")
    model=Model("active",allow_same_ref=True)
    model.load_state_dict(weights,strict=True)
    return model.eval(),cfg


def fit(a):
    from neural_dag_joint_pointers_v90 import Model,collate,targets
    import vm_gsm8k_grounded_dag_v79 as data

    cpu0,wall0=process_time(),perf_counter()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if not PARENT_STEP<a.steps<=1800 or a.threads!=1:
        raise ValueError("extension requires absolute step 451..1800 and unchanged one-thread setting")
    parent_path=a.parent_dir.resolve()
    output_path=a.out.resolve()
    if (output_path==parent_path or parent_path in output_path.parents or output_path in parent_path.parents):
        raise ValueError("extension output may not overlap the historical V90 artifact directory")
    parent,receipt=verified_parent(parent_path,a.seed)
    historical=receipt["config"]
    source_hash=_sha(a.source.read_bytes())
    if source_hash!=PIN:
        raise ValueError("not pinned official GSM8K TRAIN bytes")
    rows=list(data.training_rows(source=a.source,limit=127,include_division=False))
    counts=coverage(rows)
    texts=[r["prompt"] for r in rows]
    plans=[r["path"] for r in rows]
    identities=dict(
        source_sha256=source_hash,data_sha256=_sha(_json(rows)),inputs_sha256=_sha(_json(texts)),
        targets_sha256=_sha(_json(plans)),data_code_sha256=_sha(Path(data.__file__).read_bytes()),
        architecture_sha256=_sha(Path(__file__).with_name("neural_dag_joint_pointers_v90.py").read_bytes()),
        code_sha256=_sha(Path(__file__).with_name("train_neural_dag_joint_pointers_v90.py").read_bytes()),
        v79_fit_code_sha256=_sha(Path(__file__).with_name("train_neural_grounded_dag_v79.py").read_bytes()),
    )
    if any(historical[k]!=v for k,v in identities.items()) or historical["coverage"]!=counts:
        raise ValueError("historical code/data/targets or model architecture changed")
    historical_order,future=sha256(),sha256()
    for step in range(1,a.steps+1):
        dest=historical_order if step<=PARENT_STEP else future
        dest.update(draw(a.seed,step,len(rows)).astype("<i8",copy=False).tobytes())
    if historical_order.hexdigest()!=historical["order_sha256"]:
        raise ValueError("historical schedule no longer matches pinned V90 fit")
    torch.manual_seed(a.seed)
    model=Model("active",allow_same_ref=True)
    seed_hash=_sha(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values()))
    if seed_hash!=historical["initial_sha256"]:
        raise ValueError("historical initializer changed")

    cfg=dict(historical,schema=SCHEMA,steps=a.steps,order_sha256=future.hexdigest(),
             initial_sha256=_sha(b"".join(v.detach().numpy().tobytes() for v in parent["model"].values())),
             parent_step=PARENT_STEP,parent_schema=PARENT_SCHEMA,parent_receipt_sha256=PARENT_RECEIPTS[a.seed],
             parent_config_sha256=_sha(_json(historical)), parent_order_sha256=historical["order_sha256"],
             parent_initial_sha256=seed_hash,parent_weights_sha256=receipt["weights_sha256"],
             parent_native_sha256=receipt["native_sha256"],parent_optimizer_sha256=receipt["optimizer_sha256"],
             code_sha256=_sha(Path(__file__).read_bytes()),parent_code_sha256=historical["code_sha256"],
             continuation="original V90 active AdamW/model/CPU RNG without reset; future draws absolute")
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    native,weights,portable=(a.out/ARTIFACTS[k] for k in ("native","weights","optimizer"))
    start=PARENT_STEP
    history=[]
    state=parent
    if a.resume:
        if not native.exists():
            restore(weights,portable,native)
        state=torch.load(native,map_location="cpu",weights_only=True)
        if state["contract"]!=cfg or not PARENT_STEP<state["step"]<=a.steps:
            raise ValueError("changed V94 extension resume contract")
        start,history=state["step"],state["history"]
        if [h["step"] for h in history]!=extension_schedule(start,terminal=start==a.steps):
            raise ValueError("incomplete V94 history; inherited step 450 belongs only to V90")
    elif any(p.exists() for p in (native,weights,portable)):
        raise FileExistsError("existing V94 fit artifacts")
    model.load_state_dict(state["model"],strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    previous_cpu=sum(h["cpu"] for h in history)
    previous_wall=sum(h["wall"] for h in history)
    ct,wt=cpu0,wall0
    checkpoints=set(extension_schedule(a.steps,terminal=True))
    for step in range(start+1,a.steps+1):
        idx=draw(a.seed,step,len(rows))
        x=collate([texts[i] for i in idx])
        y=targets([plans[i] for i in idx],x["num_mask"],allow_same_ref=True)
        loss,metrics=objective(model(**x),y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite V94 joint loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in checkpoints:
            c,w=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),cpu=c-ct,wall=w-wt,**metrics))
            ct,wt=c,w
            save(native,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
    if [h["step"] for h in history]!=sorted(checkpoints) or not native.is_file():
        raise RuntimeError("incomplete continuation checkpoint schedule")
    if not weights.exists() or start<a.steps:
        tmp=a.out/"weights.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
        tmp.replace(weights)
    draft=a.out/"optimizer.pending.npz"
    draft.unlink(missing_ok=True)
    dump(native,weights,draft)
    draft.replace(portable)
    current_cpu,current_wall=process_time()-cpu0,perf_counter()-wall0
    result=dict(config=cfg,results=counts,history=history,parent_history=receipt["history"],
                steps=a.steps,starting_step=start,parent_step=PARENT_STEP,invocation_updates=a.steps-start,
                cpu_seconds=current_cpu,wall_seconds=current_wall,
                extension_cpu_seconds=previous_cpu+current_cpu,extension_wall_seconds=previous_wall+current_wall,
                inherited_cpu_seconds=receipt["cpu_seconds"],inherited_wall_seconds=receipt["wall_seconds"],
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for key,name in ARTIFACTS.items():
        p=a.out/name
        result[key+"_sha256"]=_sha(p.read_bytes())
        result[key+"_bytes"]=p.stat().st_size
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("active",),default="active")
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--parent-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    print(json.dumps(fit(a),indent=2,allow_nan=False))
