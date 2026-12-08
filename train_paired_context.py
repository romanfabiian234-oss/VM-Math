"""Train pair-aware text layouts from scratch, under exactly matched splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from learned_arithmetic_chain import save
from learned_gsm_baseline import tokens
from learned_operation_triplets import triplet_loss
from learned_paired_context import PairedContext
from paired_pointer_corpus import load
from train_constant_planner import batch,prepare


def extended_vocab(original,trainfile):
    words=set()
    # Publication pin is separately checked by paired_pointer_corpus.load.
    for line in trainfile.read_bytes().splitlines():
        row=json.loads(line)
        for q in row["queries"]:
            words.update(tokens(q["question"]))
    return [*original,*sorted(words-set(original))]


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    original,numbers,_=prepare(a.gsm)
    p=a.data/"train.jsonl"
    vocab=extended_vocab(original,p)
    labeled=load(a.data,vocab,numbers,"train")
    rows=[item[0] for item in labeled]
    if len(rows)%2 or len(rows)!=19200:
        raise ValueError("expected exactly 9,600 whole train pairs")
    net=PairedContext(vocab,a.mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.0009)
    contract=dict(version=1,arm="enhanced",triplets="reconciled",joint_operands="triplet",
                  paired_context=a.mode,seed=a.seed,batch=a.batch,
                  train_sha256=sha256(p.read_bytes()).hexdigest(),constants=[str(c) for c in numbers],
                  original_vocab=len(original),augmented_vocab=len(vocab))
    loc=a.out/"resume.pt"
    history=[]
    start=0
    a.out.mkdir(parents=True,exist_ok=True)
    if a.resume:
        old=torch.load(loc,weights_only=True,map_location="cpu")
        if old["contract"]!=contract or not 0<old["step"]<=a.steps:
            raise ValueError("incompatible paired continuation")
        start=old["step"];history=old["history"]
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
    elif loc.exists():
        raise FileExistsError(loc)
    begin,cs=time.perf_counter(),time.process_time()
    for j in range(start+1,a.steps+1):
        g=np.random.default_rng(np.random.SeedSequence([246271,a.seed,j]))
        pairs=g.integers(0,len(rows)//2,a.batch//2)
        selected=np.stack((2*pairs,2*pairs+1),axis=1).flatten()
        t,x,m,o,l,r=batch(rows,selected)
        op,_,_,cube=net(t,x,m,o.shape[1],with_cube=True)
        loss=triplet_loss(op,cube,o,l,r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            info=dict(step=j,loss=float(loss.detach()))
            history.append(info)
            save(loc,dict(step=j,contract=contract,history=history,model=net.state_dict(),
                          optimizer=opt.state_dict()))
            print(json.dumps(info),flush=True)
    wall,cpu=time.perf_counter()-begin,time.process_time()-cs
    w=a.out/"weights.npz"
    tmp=a.out/"weights.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),vocab=np.asarray(vocab),
                            **{k:t.detach().numpy() for k,t in net.state_dict().items()})
    tmp.replace(w)
    result=dict(config=contract,parameters=sum(x.numel() for x in net.parameters()),training_pairs=len(rows)//2,
                starting_step=start,steps=a.steps,history=history,wall_seconds=wall,cpu_seconds=cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_sha256=sha256(w.read_bytes()).hexdigest())
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("gsm","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=("whole","split"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=1700)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--batch",type=int,default=40)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=4000 or not 8<=a.batch<=64 or a.batch%2:
        p.error("pilot training budget")
    print(json.dumps(run(a),indent=2))
