"""From-scratch paired route comparison without opening held rows for optimization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_tree_scope import catalog
from learned_arithmetic_chain import save
from learned_goal_tree import (GoalTree,batch_inputs,batch_targets,loss,pack_question,prefix,train_vocab)


CORPUS="17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
TRAIN_PIN="f738b42166cd3cc9c686de05552e3f9c59181a7864c884b08f50f82186d6faa0"


def restore_public(path):
    with np.load(path,allow_pickle=False) as z:
        c=json.loads(str(z["metadata"]))
        v=z["vocab"].tolist()
        model=GoalTree(len(v),c["route"],d=c["width"])
        model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in {"vocab","metadata"}})
    return model.eval(),v,c


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    stage=perf_counter()
    if sha256((a.gsm/"train.jsonl").read_bytes()).hexdigest()!=CORPUS: raise ValueError("wrong input corpus")
    data,stats=catalog(a.gsm,("train",))
    rows=data["train"]
    if stats["train"]["checked_tree_targets_sha256"]!=TRAIN_PIN: raise ValueError("fit target digest differs")
    vocab=train_vocab(r[1] for r in rows)
    word=dict(zip(vocab,range(len(vocab)),strict=True))
    encoded=[(pack_question(q,word),prefix(t)) for _,q,_,t in rows]
    torch.manual_seed(a.seed)
    model=GoalTree(len(vocab),a.route)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    ck=out/"resume.pt"
    config=dict(architecture="goal-tree-v0",route=a.route,seed=a.seed,width=model.d,pinned_train_sha256=TRAIN_PIN,
                params=sum(x.numel() for x in model.parameters()),train_rows=len(rows),vocabulary="questions of checked fit only",
                optimizer="AdamW",lr=.001,batch=32)
    if a.resume:
        z=torch.load(ck,map_location="cpu",weights_only=True)
        if not 0<z["step"]<=a.steps or z["contract"]!=config: raise ValueError("different resume config")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,hist=z["step"],z["history"]
    else:
        if ck.exists(): raise FileExistsError(ck)
        old,hist=0,[]
    wall,cpu=perf_counter(),process_time()
    for step in range(old+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence((245077,a.seed,step)))
        seq=[encoded[i] for i in rng.integers(0,len(encoded),config["batch"])]
        x,p,v=batch_inputs([item[0] for item in seq])
        z,q,pr,r=batch_targets([item[1] for item in seq])
        a1,a2=model.supervised(x,p,v,z,pr,r)
        value=loss(a1,a2,z,q)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            row=dict(step=step,loss=float(value.detach()))
            hist.append(row)
            save(ck,dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                         contract=config,history=hist))
            print(json.dumps(row),flush=True)
    w=out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(config,sort_keys=True)),vocab=np.asarray(vocab),
                            **{n:t.detach().numpy() for n,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    res=dict(steps=a.steps,starting_step=old,weights_sha256=sha256(w.read_bytes()).hexdigest(),
             config=config,history=hist,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
             elapsed_total_seconds=perf_counter()-stage,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=out/"result.tmp"
    tmp.write_text(json.dumps(res,sort_keys=True,indent=2)+"\n")
    tmp.replace(out/"result.json")
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--route",choices=("previous","parent"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=700)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=950: p.error("bounded pilot only")
    print(json.dumps(run(a),indent=2,allow_nan=False))
