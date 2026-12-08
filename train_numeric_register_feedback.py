"""Feedback from learned arithmetic into later register keys; no oracle state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn

from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from batched_neural_math import step_all
from learned_arithmetic_chain import save
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_operation_triplets import triplet_loss
from neural_trace_corpus import mentions
from train_constant_planner import CORE,MENTIONS,batch,prepare


FEATURES=83
STEPS=220
MODES=("actual","control","permuted","off")


def encode(value,control=False):
    a=np.zeros(FEATURES,np.float32)
    if value is None:return a
    n=int(value)
    if value.denominator!=1 or not 0<=n<10**8:raise ValueError("numeric ledger value outside closed domain")
    a[:3]=1,float(n==0),len(str(n))/8
    bits="31415926" if control else str(n).zfill(8)
    for i,k in enumerate(bits):a[3+10*i+int(k)]=1.
    return a


def load_arithmetic(aa,dd):
    m=arithmetic(aa)
    d=Ranker()
    with np.load(dd,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(aa.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic companion")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    return m.eval().requires_grad_(False),d.eval().requires_grad_(False)


class Feedback:
    def __init__(self,device_models,projector,mode,visible,constants,cache):
        if mode not in MODES:raise ValueError("unknown numeric feedback condition")
        self.mode,self.codec=mode,projector
        self.arith,self.div=device_models
        self.slots=[{**dict(enumerate(v)),**{MENTIONS+j:c for j,c in enumerate(constants)}} for v in visible]
        self.live=[True]*len(visible)
        self.history=[]
        self.cache=cache
        self.counts=dict(computed=0,invalid=0,permuted_rows=0)

    def affect(self,key,depth):
        if self.mode=="off":return key
        if key.shape[1]!=CORE+depth or len(self.history)!=depth:
            raise ValueError("feedback memory not aligned to this step")
        tree=list(zip(*self.history,strict=True))
        seq=[]
        for row in tree:
            items=list(row)
            if self.mode=="permuted":
                idx=[i for i,v in enumerate(items) if v is not None]
                if len(set(items[i] for i in idx))>=2:
                    self.counts["permuted_rows"]+=1
                    vals=[items[i] for i in idx]
                    for i,v in zip(idx,vals[1:]+vals[:1],strict=True):items[i]=v
            seq.append([encode(x,self.mode=="control") for x in items])
        z=torch.from_numpy(np.asarray(seq)).to(device=key.device,dtype=key.dtype)
        return torch.cat((key[:,:CORE],key[:,CORE:]+.35*self.codec(z)),dim=1)

    @torch.no_grad()
    def observe(self,step,op,left,right):
        if len(self.history)!=step:raise ValueError("unexpected runtime depth")
        values=[None]*len(self.live)
        work=[]
        for i,(o,l,r) in enumerate(zip(op.tolist(),left.tolist(),right.tolist(),strict=True)):
            if not self.live[i]:continue
            if o==4:
                self.live[i]=False;continue
            x,y=self.slots[i].get(l),self.slots[i].get(r)
            if x is None or y is None:
                self.live[i]=False;self.counts["invalid"]+=1;continue
            work.append((i,(o,x,y)))
        missing=list(dict.fromkeys(k for _,k in work if k not in self.cache))
        if missing:self.cache.update(zip(missing,step_all(self.arith,self.div,missing),strict=True))
        for i,k in work:
            v=self.cache[k]
            if v is None:
                self.live[i]=False;self.counts["invalid"]+=1
            else:
                self.slots[i][CORE+step]=v
                values[i]=v;self.counts["computed"]+=1
        if len(self.cache)>40000:self.cache.clear()
        self.history.append(values)


def project(w):
    r=nn.Linear(FEATURES,w,bias=False)
    nn.init.zeros_(r.weight)
    return r


def answer(net,codec,mode,arith,constants,t,pos,m,steps,quantities,cache,*,cubes=False):
    ctx=net.planner_context(t,pos,m)
    fb=Feedback(arith,codec,mode,quantities,constants,cache)
    y=net.rollout_context(ctx,m,steps,with_cube=cubes,register_feedback=fb)
    return y,fb.counts


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,v,base=load_checkpoint(a.base)
    if base.get("triplets")!="reconciled" or any(base.get(s) for s in ("step_reading","quantity_context_route","lexical_mode")):
        raise ValueError("unsupported numerical-feedback base")
    net.eval().requires_grad_(False)
    w,constants,d,ids=prepare(a.gsm,include_source_ids=True)
    if v!=w or set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):raise ValueError("source mismatch")
    vis=read(a.gsm,"train")
    x=ids["enhanced"]["train"];rows=d["enhanced"]["train"]
    q=[[t[1] for t in mentions(vis[j]["question"],words=True)] for j in x]
    if any(len(z)!=len(r[1]) for z,r in zip(q,rows,strict=True)):raise ValueError("ambiguous input span alignment")
    model=project(net.initial.out_features if isinstance(net.initial,nn.Linear) else base.get("triplet_width",96))
    arithmetic=load_arithmetic(a.arithmetic,a.division)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    cfg=dict(seed=base["seed"],arm=a.mode,steps=STEPS,lr=.003,version=1,
             projector_shape=list(model.weight.shape),feedback_scale=.35,
             base_sha256=sha256(a.base.read_bytes()).hexdigest(),
             train_ids_sha256=sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest(),
             arithmetic_sha256=sha256(a.arithmetic.read_bytes()).hexdigest(),
             division_sha256=sha256(a.division.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    if a.resume:
        native=torch.load(cp,weights_only=True,map_location="cpu")
        if native["contract"]!=cfg or not 1<=native["step"]<=STEPS:raise ValueError("changed numeric feedback scope")
        model.load_state_dict(native["model"]);opt.load_state_dict(native["optimizer"])
        old,hist=native["step"],native["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,hist=0,[]
    cache={}
    for i in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([12981,base["seed"],i]))
        sub=rng.integers(0,len(rows),32).tolist()
        r=[rows[k] for k in sub];qty=[q[k] for k in sub]
        t,p,m,op,left,right=batch(r,np.arange(len(r)))
        (z,_,_,cube),counts=answer(net,model,a.mode,arithmetic,constants,t,p,m,op.shape[1],qty,cache,cubes=True)
        loss=triplet_loss(z,cube,op,left,right)
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if i%55==0:
            hist.append(dict(step=i,loss=float(loss.detach()),**counts))
            save(cp,dict(step=i,contract=cfg,model=model.state_dict(),optimizer=opt.state_dict(),history=hist))
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:t.detach().numpy() for k,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    z=dict(config=cfg,steps=STEPS,history=hist,weights_sha256=sha256(w.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    temp=a.out/"result.tmp";temp.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");temp.replace(a.out/"result.json")
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=("actual","control"),required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
