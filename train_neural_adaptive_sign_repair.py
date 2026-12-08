"""Repair only the signed learned terminal head of a frozen adaptive bit scan."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_neural_adaptive_control import (
    SCHEMA, _batch, _data, _criterion, _words, load_router,
)


REPAIR="signed-head-finite-and-observed-mirrors-v1"
WEIGHT=(.40,.30,.30)
ORIGINAL_BATCH=40
MIRROR_BATCH=40


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def _state_hash(named):
    h=sha256()
    for key,tensor in sorted(named.items()):
        h.update(key.encode()+b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _finite():
    # Independent target oracle over the *finite latent alphabet*, used only
    # in fitting/audit. Within-sign cells must distinguish all relationships.
    cases=list(product(range(3),range(2),range(2)))
    features=torch.tensor([[int(s==k) for k in range(3)]+[a,b] for s,a,b in cases],dtype=torch.float32)
    gold=torch.tensor([(0 if a else 2) if a!=b else (2-s if a else s)
                       for s,a,b in cases],dtype=torch.long)
    return cases,features,gold


def _mirrors(rows):
    # Derived only from magnitudes physically present in authentic TRAIN
    # branch operands. Same absolute bits receive all four sign placements,
    # including both equality controls and both directed opposing signs.
    unique={}
    for a,b,_,_,_ in rows:
        for _,bits in (a,b):
            if bool(bits.any()):
                unique.setdefault((len(bits),bits.tobytes()),bits.copy())
    if not unique:
        raise ValueError("missing nonzero learned scan mirrors")
    examples=[]
    labels=[]
    for bits in unique.values():
        for a,b in product(range(2),repeat=2):
            examples.append(((a,bits),(b,bits)))
            labels.append(1 if a==b else 0 if a else 2)
    return examples,torch.tensor(labels,dtype=torch.long),len(unique)


@torch.inference_mode()
def _features(model,words):
    encoded=[]
    for start in range(0,len(words[0]),256):
        z=tuple(t[start:start+256] for t in words)
        _,prefix=model(*z,prefix=True)
        latent=prefix[:,-1].softmax(-1)
        encoded.append(torch.cat((latent,z[2].to(latent.dtype)),dim=-1))
    # Clone *outside* inference mode at call sites, for backward to save them.
    return torch.cat(encoded,dim=0)


def _compare_scan(model,reference):
    current=model.scan.state_dict()
    return list(current)==list(reference) and all(torch.equal(current[k],v) for k,v in reference.items())


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    model,base=load_router(a.weights)
    if base.get("arm")!="full" or base.get("seed")!=a.seed or base.get("repair") is not None:
        raise ValueError("expected matching unmodified full router weights")
    parents=base["coverage"]["parents"]
    raw,rows=_data(a.seed,parents)
    data_hash=_sha(_json(raw))
    if data_hash!=base["data_sha256"]:
        raise ValueError("base TRAIN trace fingerprint differs")
    base_scan={k:v.detach().clone() for k,v in model.scan.state_dict().items()}
    scan_sha=_state_hash(base_scan)
    signed_initial=_state_hash(model.signed.state_dict())
    model.scan.requires_grad_(False)
    model.signed.requires_grad_(True)
    cases,finite,finite_y=_finite()
    originals,original_y,_=_batch(rows)
    mirror,mirror_y,unique=_mirrors(rows)
    mirror_words=_words(mirror)
    original_x=_features(model,originals).clone()
    mirror_x=_features(model,mirror_words).clone()
    if not bool(torch.isfinite(original_x).all() and torch.isfinite(mirror_x).all()):
        raise ValueError("nonfinite frozen scan state")

    def draw(step):
        rng=np.random.default_rng(np.random.SeedSequence([18200971,a.seed,step]))
        return rng.integers(0,len(rows),ORIGINAL_BATCH),rng.integers(0,len(mirror),MIRROR_BATCH)

    order=sha256()
    for j in range(1,a.steps+1):
        for x in draw(j):
            order.update(x.astype("<i8",copy=False).tobytes())
    coverage=dict(base["coverage"],original_branch_states=len(rows),distinct_magnitudes=unique,
                  mirrored_branch_states=len(mirror),finite_semantic_states=len(finite_y))
    cfg=dict(schema=SCHEMA,arm="full",repair=REPAIR,seed=a.seed,threads=a.threads,steps=a.steps,
             lr=.01,weight_decay=.01,loss_weights=list(WEIGHT),training_batches=[12,ORIGINAL_BATCH,MIRROR_BATCH],
             coverage=coverage,data_sha256=data_hash,base_weights_sha256=_sha(a.weights.read_bytes()),
             base_config_sha256=_sha(_json(base)),base_steps=base["steps"],
             scan_tensors_sha256=scan_sha,initial_signed_tensors_sha256=signed_initial,
             code_sha256=_sha(Path(__file__).read_bytes()),
             generator_sha256=_sha(Path(__file__).with_name("vm_adaptive_control_program_data.py").read_bytes()),
             order_sha256=order.hexdigest(),input_sha256=_sha(b"".join(
                 z.numpy().tobytes() for z in (finite,finite_y,original_x,original_y,mirror_x,mirror_y))),
             parameters=sum(p.numel() for p in model.parameters()),
             trained_parameters=sum(p.numel() for p in model.signed.parameters()))
    opt=torch.optim.AdamW(model.signed.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed sign repair resume contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        if not _compare_scan(model,base_scan):
            raise ValueError("resume altered frozen adaptive scan tensors")
        old,h=z["step"],z["history"]
    else:
        if cp.exists():
            raise FileExistsError(cp)
        old,h=0,[]
    previous_cpu=sum(x["segment_cpu"] for x in h)
    previous_wall=sum(x["segment_wall"] for x in h)
    c0,w0=cpu,wall
    for j in range(old+1,a.steps+1):
        x0,x1=draw(j)
        p0=model.signed(finite)
        p1=model.signed(original_x[x0])
        p2=model.signed(mirror_x[x1])
        parts=(F.cross_entropy(p0,finite_y),F.cross_entropy(p1,original_y[x0]),F.cross_entropy(p2,mirror_y[x1]))
        z=sum(w*x for w,x in zip(WEIGHT,parts,strict=True))
        opt.zero_grad(set_to_none=True);z.backward()
        torch.nn.utils.clip_grad_norm_(model.signed.parameters(),1.)
        opt.step()
        if j%45==0 or j==a.steps:
            if not _compare_scan(model,base_scan):
                raise ValueError("frozen adaptive scan tensors changed")
            c,w=process_time(),perf_counter()
            h.append(dict(step=j,loss=[float(x.detach()) for x in parts],
                          finite_exact=int((p0.argmax(-1)==finite_y).sum()),
                          original_batch_exact=int((p1.argmax(-1)==original_y[x0]).sum()),
                          mirror_batch_exact=int((p2.argmax(-1)==mirror_y[x1]).sum()),
                          segment_cpu=c-c0,segment_wall=w-w0))
            save(cp,dict(step=j,contract=cfg,history=h,model=model.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            c0,w0=c,w
    model.eval()
    with torch.inference_mode():
        f=model.signed(finite).argmax(-1)
        o=model.signed(original_x).argmax(-1)
        r=model.signed(mirror_x).argmax(-1)
    stats=dict(coverage,scan_bit_exact=_compare_scan(model,base_scan),
               final_signed_tensors_sha256=_state_hash(model.signed.state_dict()),
               finite_exact=int((f==finite_y).sum()),original_exact=int((o==original_y).sum()),
               original_branch_exact=sum(_criterion(v,q[3])==_criterion(q[2],q[3])
                                         for v,q in zip(o.tolist(),rows,strict=True)),
               mirror_exact=int((r==mirror_y).sum()),
               finite_cells=[dict(inputs=list(x),expected=int(y),predicted=int(p))
                             for x,y,p in zip(cases,finite_y,f,strict=True)])
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=cfg,results=stats,steps=a.steps,starting_step=old,history=h,
                weights_sha256=_sha(w.read_bytes()),cpu_seconds=previous_cpu+process_time()-cpu,
                wall_seconds=previous_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=180:p.error("bounded signed-head repair only")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
