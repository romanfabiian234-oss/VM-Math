"""Fit one narrow neural decision from verified restoring square-root traces."""

import argparse
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model


SCHEMA = "vm_root_digit_policy_v1"
FIT_MIN_BITS, FIT_MAX_BITS = 4, 12


class RootDigitPolicy(nn.Module):
    """Predict retain (0) or subtract (1) given only the comparator relation."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3,8),nn.Tanh(),nn.Linear(8,2))

    def forward(self, relation):
        if relation.dtype != torch.long:
            raise ValueError("relation must be long")
        return self.net(F.one_hot(relation,num_classes=3).to(self.net[0].weight.dtype))


def simple_policy():
    """Exact comparator predicate control, independently used as a baseline."""
    return np.asarray([0,1,1],dtype=np.uint8)


@torch.inference_mode()
def compile_policy(model):
    """Return learned table in canonical less/equal/greater order."""
    r = torch.arange(3,dtype=torch.long,device=model.net[0].weight.device)
    return model(r).argmax(dim=-1).cpu().numpy().astype(np.uint8)


def choose(model, relations):
    """Return a boolean vector for the packed restoring root callback."""
    x = np.asarray(relations)
    if x.ndim!=1 or x.dtype.kind not in "iu" or np.any((x<0)|(x>2)):
        raise ValueError("expected one comparator relation per lane")
    return compile_policy(model)[x].astype(bool)


def load_policy(weights):
    model_state,cfg = public_model(Path(weights))
    if cfg.get("schema")!=SCHEMA or cfg.get("fit_widths")!=list(range(FIT_MIN_BITS,FIT_MAX_BITS+1)):
        raise ValueError("unsupported root digit checkpoint contract")
    model = RootDigitPolicy()
    model.load_state_dict(model_state)
    return model.eval(),cfg


def _verified_trace(radicand):
    """Only for offline training; checks every prefix against math.isqrt."""
    w = radicand.bit_length()
    if not FIT_MIN_BITS<=w<=FIT_MAX_BITS:
        raise ValueError("training radicand outside permitted widths")
    root,rem,prefix = 0,0,0
    for shift in range(2*((w-1)//2),-1,-2):
        digit = (radicand >> shift) & 3
        prefix = 4*prefix+digit
        fresh = 4*rem+digit
        trial = 4*root+1
        relation = 0 if fresh<trial else 1 if fresh==trial else 2
        take = int(fresh>=trial)
        root,rem = 2*root+take, fresh-take*trial
        oracle = isqrt(prefix)
        if root!=oracle or rem!=prefix-oracle*oracle or take!=oracle%2:
            raise ValueError("restoring trace failed independent prefix check")
        yield relation,take
    if prefix!=radicand or root!=isqrt(radicand):
        raise ValueError("restoring trace failed full radicand check")


def training_traces():
    counts = np.zeros((FIT_MAX_BITS-FIT_MIN_BITS+1,3),dtype=np.int64)
    rows = []
    for v in range(1 << (FIT_MIN_BITS-1),1 << FIT_MAX_BITS):
        w=v.bit_length()
        for r,take in _verified_trace(v):
            rows.append((w,r,take))
            counts[w-FIT_MIN_BITS,r] += 1
    data=np.asarray(rows,dtype=np.uint8)
    if np.any(counts==0):
        raise ValueError("fit data missed a relation at a permitted width")
    return data, counts


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c0,w0=process_time(),perf_counter()
    data,counts=training_traces()
    x=torch.from_numpy(data[:,1].astype(np.int64))
    y=torch.from_numpy(data[:,2].astype(np.int64))
    torch.manual_seed(a.seed)
    model=RootDigitPolicy()
    cfg=dict(schema=SCHEMA,seed=a.seed,steps=a.steps,threads=a.threads,lr=.02,weight_decay=.01,
             batch_size=128,fit_widths=list(range(FIT_MIN_BITS,FIT_MAX_BITS+1)),
             fit_parent_count=(1<<FIT_MAX_BITS)-(1<<(FIT_MIN_BITS-1)),
             action_count=len(data),fit_trace_sha256=sha256(data.tobytes()).hexdigest(),
             code_sha256=_sha(Path(__file__)),parameters=sum(v.numel() for v in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        state=torch.load(cp,map_location="cpu",weights_only=True)
        if state["contract"]!=cfg or not 0<state["step"]<=a.steps:
            raise ValueError("changed root digit fit contract")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        old,hist=state["step"],state["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,hist=0,[]
    prev_c=sum(x["segment_cpu"] for x in hist);prev_w=sum(x["segment_wall"] for x in hist)
    c,w=c0,w0
    for j in range(old+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([791061,a.seed,j]))
        ids=rng.integers(0,len(data),cfg["batch_size"])
        loss=F.cross_entropy(model(x[ids]),y[ids])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if j%75==0 or j==a.steps:
            c1,w1=process_time(),perf_counter()
            hist.append(dict(step=j,loss=float(loss.detach()),learned_table=compile_policy(model).tolist(),
                             segment_cpu=c1-c,segment_wall=w1-w))
            save(cp,dict(step=j,contract=cfg,history=hist,model=model.state_dict(),optimizer=opt.state_dict()))
            c,w=c1,w1
    table=compile_policy(model)
    model.eval()
    with torch.no_grad():
        z=model(torch.arange(3,dtype=torch.long))
        logits=z.tolist()
    weights=a.out/"weights.npz"
    with weights.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    weights.with_suffix(".tmp").replace(weights)
    result=dict(config=cfg,starting_step=old,history=hist,
                results=dict(learned_table=table.tolist(),simple_table=simple_policy().tolist(),
                             correct_relation_cells=int(np.sum(table==simple_policy())),
                             correct_training_actions=int(np.sum(table[data[:,1]]==data[:,2])),
                             relation_counts_by_width=counts.tolist(),learned_logits=logits),
                weights_sha256=_sha(weights),cpu_seconds=prev_c+process_time()-c0,
                wall_seconds=prev_w+perf_counter()-w0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 0<=a.seed<2**31 or not 1<=a.steps<=600:p.error("bounded CPU local fit only")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
