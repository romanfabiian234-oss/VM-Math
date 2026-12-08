"""Matched byte event linker: independent pooling versus local cross-alignment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from learned_arithmetic_chain import save
from train_event_evidence_linker import (
    Linker, MAX_EVENTS, _exact_state, batch, digest, evaluate, training_data,
)


ARMS=("pooled","aligned")
SCHEMA="vm-event-byte-alignment-v1"


class AlignmentLinker(Linker):
    """Only representation differs; encoder/scorers have identical weights."""
    def __init__(self,arm):
        super().__init__()
        self.arm=arm

    def local_bytes(self,x):
        # Local convolutions retain relative order. No absolute coordinates,
        # candidate IDs or candidate positions are passed to the scorer.
        h=self.byte(x).transpose(1,2)
        return torch.cat((self.local(h),self.wide(h)),1).transpose(1,2),x.ne(0)

    def pool(self,h,valid):
        m=valid[...,None]
        mean=(h*m).sum(-2)/m.sum(-2).clamp_min(1)
        peak=h.masked_fill(~m,-1e4).amax(-2)
        peak=torch.where(m.any(-2),peak,0.)
        return self.project(torch.cat((mean,peak),-1))

    def forward(self,q,e,live):
        if self.arm=="pooled":
            return super().forward(q,e,live)
        n,m,_=e.shape
        full_q,full_qmask=self.local_bytes(q)
        full_ev,full_emask=self.local_bytes(e.flatten(0,1))
        qu=self.pool(full_q,full_qmask)
        ev_base=self.pool(full_ev,full_emask).reshape(n,m,-1)
        qv,qmask=full_q[:,::3],full_qmask[:,::3]
        ev=full_ev[:,::3].reshape(n,m,-1,full_ev.shape[-1])
        emask=full_emask[:,::3].reshape(n,m,-1)
        # Both directional context pools share one capped 3-byte-stride
        # similarity matrix. Dot products never compare raw strings/IDs.
        eq=torch.einsum("bmec,bqc->bmeq",F.normalize(ev,dim=-1),F.normalize(qv,dim=-1))*6.
        a=eq.masked_fill(~qmask[:,None,None,:],-1e4).softmax(-1)
        e_from_q=torch.einsum("bmeq,bqc->bmec",a,qv)
        c=eq.masked_fill(~emask[...,None],-1e4).softmax(-2)
        q_from_e=torch.einsum("bmeq,bmec->bmqc",c,ev)
        qe=qv[:,None].expand(-1,m,-1,-1)
        # Add only the aligned-minus-unconditioned stride residual to the
        # original full-resolution pools. Downsampling itself is not a change
        # to the unconditioned representation of either string.
        ef=ev_base+(self.pool(ev+.5*torch.tanh(ev*e_from_q),emask)-self.pool(ev,emask))
        qf=qu[:,None]+(self.pool(qe+.5*torch.tanh(qe*q_from_e),qmask[:,None].expand(-1,m,-1))
                      -self.pool(qv,qmask)[:,None])
        pair=self.interaction(qf,ef)
        logits=self.link(pair).squeeze(-1).masked_fill(~live,-1e4)
        attn=logits.softmax(1)
        pooled=torch.einsum("bm,bmd->bd",attn,ef)
        features=torch.cat((self.interaction(qu,pooled),attn.amax(1,keepdim=True),
                            live.sum(1,keepdim=True)/MAX_EVENTS),1)
        return logits,self.support(features).squeeze(-1),self.roles(pair)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--cpu-budget",type=float,default=60.)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if (not 1<=a.steps<=320 or not 3<=a.cpu_budget<=60 or a.fixture.stat().st_size>256*1024
            or digest(a.fixture)!=a.fixture_sha256):
        p.error("fixture or bounded fit contract differs")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    model=AlignmentLinker(a.arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    data=training_data(a.seed)
    contract=dict(schema=SCHEMA,seed=a.seed,arm=a.arm,steps=a.steps,threads=1,batch=24,
                  fixture_sha256=a.fixture_sha256,code_sha256=digest(Path(__file__)),
                  v1_sha256=digest(Path(__file__).with_name("train_event_evidence_linker.py")),
                  train_sha256=sha256(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
                  parameters=sum(x.numel() for x in model.parameters()),root="event_or_null",
                  aux_weight=.7,alignment_stride=3,cpu_budget=a.cpu_budget)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"checkpoint.pt"
    start=0;history=[]
    if a.resume:
        z=torch.load(ck,weights_only=True,map_location="cpu")
        if z["contract"]!=contract or not 0<z["step"]<=a.steps:
            p.error("resume contract differs")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        start=z["step"];history=z["history"]
    elif ck.exists():
        p.error("existing checkpoint requires --resume")
    t,cpu=perf_counter(),process_time()
    model.train()
    sl_sum=el_sum=0.;count=0
    for step in range(start+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([94023,a.seed,step]))
        examples=[data[i] for i in rng.integers(0,len(data),24)]
        q,e,m,y=batch(examples)
        logits,scope,roles=model(q,e,m)
        targets=torch.where(y<0,logits.shape[1],y)
        sl=F.cross_entropy(torch.cat((logits,-scope[:,None]),1),targets)
        role=torch.zeros_like(roles)
        for i,z in enumerate(examples):
            role[i,:len(z[4])]=torch.tensor(z[4],dtype=roles.dtype)
        el=F.binary_cross_entropy_with_logits(roles[m],role[m])
        opt.zero_grad(set_to_none=True)
        (sl+.7*el).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        sl_sum+=float(sl.detach());el_sum+=float(el.detach());count+=1
        spent=process_time()-cpu
        limit=spent>=a.cpu_budget-1.0
        if step%40==0 or step==a.steps or limit:
            history.append(dict(step=step,root_event_null_loss=sl_sum/count,auxiliary_actor_action_loss=el_sum/count))
            save(ck,dict(step=step,contract=contract,history=history,model=model.state_dict(),optimizer=opt.state_dict()))
            sl_sum=el_sum=0.;count=0
        if limit and step<a.steps:
            raise RuntimeError(f"fit CPU cap at step {step}; checkpoint kept, no held predictions")
    fit_wall,fit_cpu=perf_counter()-t,process_time()-cpu
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    restored=torch.load(ck,map_location="cpu",weights_only=True)
    if (restored["contract"]!=contract or restored["step"]!=a.steps or restored["history"]!=history
            or not _exact_state(restored["model"],model.state_dict())
            or not _exact_state(restored["optimizer"],opt.state_dict())):
        raise ValueError("checkpoint readback mismatch")
    with np.load(w,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))!=contract or any(
                not np.array_equal(z[k],v.detach().numpy()) for k,v in model.state_dict().items()):
            raise ValueError("public weights readback mismatch")
    # Do not parse held examples or their labels until optimizer work ends.
    if digest(a.fixture)!=a.fixture_sha256:
        p.error("held bytes changed")
    panel=json.loads(a.fixture.read_text())
    rows=panel["rows"] if isinstance(panel,dict) else panel
    if not isinstance(rows,list) or not 1<=len(rows)<=128 or len({x["id"] for x in rows})!=len(rows):
        p.error("invalid held inventory")
    t,cpu=perf_counter(),process_time()
    result=evaluate(model.eval(),rows)
    held_wall,held_cpu=perf_counter()-t,process_time()-cpu
    metrics=dict(config=contract,history=history,starting_step=start,weights_sha256=digest(w),checkpoint_sha256=digest(ck),
                 fit_wall_seconds=fit_wall,fit_cpu_seconds=fit_cpu,held_wall_seconds=held_wall,held_cpu_seconds=held_cpu,
                 wall_seconds=fit_wall+held_wall,cpu_seconds=fit_cpu+held_cpu,
                 within_cpu_budget=fit_cpu+held_cpu<=a.cpu_budget,
                 checkpoint_readback=dict(step=restored["step"],weights_exact=True,optimizer_exact=True,public_exact=True),
                 results=result)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(metrics,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    print(json.dumps(dict(config=contract,results=result["summary"],cpu_seconds=metrics["cpu_seconds"]),sort_keys=True))


if __name__=="__main__":
    main()
