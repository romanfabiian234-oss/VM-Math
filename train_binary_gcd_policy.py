"""Learn binary GCD transition selection; exact arithmetic is offline supervision only."""
import argparse
from hashlib import sha256
from math import gcd
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save

HALT,BOTH_EVEN,A_EVEN,B_EVEN,A_GT,B_GT=range(6)
STEPS=1000


def action(a,b):
    if not a or not b or a==b:return HALT
    if not (a&1) and not (b&1):return BOTH_EVEN
    if not a&1:return A_EVEN
    if not b&1:return B_EVEN
    return A_GT if a>b else B_GT


def teacher_trace(a,b):
    original=(a,b); saved=1; output=[]
    while True:
        tag=action(a,b);output.append((a,b,tag))
        if tag==HALT:
            assert saved*max(a,b)==gcd(*original)
            return output
        if tag==BOTH_EVEN:
            a//=2;b//=2;saved*=2
        elif tag==A_EVEN:a//=2
        elif tag==B_EVEN:b//=2
        elif tag==A_GT:a-=b
        else:b-=a
        if len(output)>200:raise ValueError("incorrectly cycling oracle trace")


def pairs(rng,width,n_per):
    top=1<<width; out=[]
    def even():
        return int(rng.integers(1,top//2))*2
    def odd():
        return int(rng.integers(0,top//2))*2+1
    for j in range(n_per):
        k=int(rng.integers(1,top))
        out.append(((k,k),(0,k),(k,0))[j%3])
        a,b=even(),even()
        while a==b:b=even()
        out.append((a,b))
        out.extend([(even(),odd()),(odd(),even())])
        if j%2:
            a,b=odd(),odd()
            while a==b:b=odd()
        else:
            a=int(rng.integers(0,top//2-1))*2+1
            b=a+2
        a,b=max(a,b),min(a,b)
        out.extend([(a,b),(b,a)])
    return np.asarray(out,dtype=np.int64)[rng.permutation(len(out))]


def pack(xs,width):
    vals=np.asarray(xs,dtype=np.int64)
    if vals.ndim!=2 or vals.shape[1]!=2 or np.any(vals<0) or np.any(vals>=1<<width):raise ValueError("pair out of width")
    shifts=np.arange(width-1,-1,-1,dtype=np.int64)
    p=vals[:,None,:]>>shifts[None,:,None]
    bits=torch.from_numpy((p&1).astype(np.float32))
    cmp=torch.from_numpy((1+np.sign(p[:,:,0]-p[:,:,1])).astype(np.int64))
    y=torch.tensor([action(int(a),int(b)) for a,b in vals])
    return bits,cmp,y


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(2,40,batch_first=True)
        self.prefix=nn.Linear(40,3)
        self.head=nn.Sequential(nn.Linear(45,34),nn.GELU(),nn.Linear(34,6))

    def forward(self,seq):
        states,end=self.encoder(seq)
        p=self.prefix(states)
        z=torch.cat((end.squeeze(0),p[:,-1],seq[:,-1]),dim=1)
        return self.head(z),p


def panels():
    out={}
    for width in (10,16,24,32,40):
        rng=np.random.default_rng(423211+width)
        balanced=pairs(rng,width,160)
        traces=[teacher_trace(*map(int,row)) for row in pairs(rng,width,26)]
        src=pack(balanced,width)
        rows=pack([(a,b) for t in traces for a,b,_ in t],width)
        assert torch.equal(rows[-1],torch.tensor([tag for t in traces for _,_,tag in t]))
        lens=tuple(map(len,traces))
        h=lambda ts: sha256(b"".join(t.numpy().tobytes() for t in ts)).hexdigest()
        out[str(width)]=(src,rows,lens,dict(input=h((src[0],rows[0])),oracle=h((*src[1:],*rows[1:],torch.tensor(lens)))))
    return out


@torch.inference_mode()
def check(model,prepared):
    results={}
    for width,(balanced,rolling,lens,seal) in prepared.items():
        seq,cmp,labels=balanced
        scores,pre=model(seq);winner=scores.argmax(1)
        mode=winner.eq(labels);cmp_ok=pre.argmax(2).eq(cmp)
        traces=[]
        s=0
        for seq_chunk in rolling[0].split(512):
            traces.append(model(seq_chunk)[0].argmax(1))
        path=torch.cat(traces).eq(rolling[-1])
        keep=[]; longpath=[]
        for m in lens:
            keep.append(bool(path[s:s+m].all()));longpath.append(m);s+=m
        results[width]=dict(seal=seal,one_step_n=len(labels),one_step=int(mode.sum()),
             correct_per_action=[int((mode&labels.eq(j)).sum()) for j in range(6)],
             final_compare=int(cmp_ok[:,-1].sum()),complete_compare=int(cmp_ok.all(1).sum()),
             odd_order_actions_n=int(((labels==A_GT)|(labels==B_GT)).sum()), # Includes near-equal and ordinary odd inputs.
             traces_n=len(lens),traces_actions=len(path),traces_action_correct=int(path.sum()),
             complete_oracle_trace=sum(keep),longest_teacher_trace=max(longpath))
    return results


def run(cfg):
    torch.set_num_threads(cfg.threads);torch.set_num_interop_threads(1);torch.manual_seed(cfg.seed)
    model=Policy();opt=torch.optim.AdamW(model.parameters(),lr=.002)
    contract=dict(version=1,seed=cfg.seed,arm=cfg.arm,steps=STEPS,params=sum(t.numel() for t in model.parameters()),
                 init_sha256=sha256(b"".join(t.detach().numpy().tobytes() for t in model.parameters())).hexdigest())
    cfg.out.mkdir(parents=True,exist_ok=True);cp=cfg.out/"resume.pt";old=0;hist=[]
    if cfg.resume:
        d=torch.load(cp,map_location="cpu",weights_only=True)
        if d["contract"]!=contract or not 1<=d["step"]<=STEPS:raise ValueError("wrong resume contract")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    wall,cpu=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([421921,cfg.seed,step]))
        width=int(rng.integers(4,13))
        x,p,y=pack(pairs(rng,width,16),width)
        score,pre=model(x)
        ce=F.cross_entropy(score,y)
        trace_loss=F.cross_entropy(pre.reshape(-1,3),p.flatten())
        loss=ce+(.30 if cfg.arm=="prefix" else 0.)*trace_loss
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%100==0:
            hist.append(dict(step=step,action=float(ce.detach()),compare=float(trace_loss.detach())))
            save(cp,dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),contract=contract,history=hist))
    results=check(model.eval(),panels())
    archive=cfg.out/"weights.npz";tmp=archive.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    tmp.replace(archive)
    evidence=dict(config=contract,results=results,weights_sha256=sha256(archive.read_bytes()).hexdigest(),history=hist,
                  wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    tmp=cfg.out/"result.tmp";tmp.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n");tmp.replace(cfg.out/"result.json")
    print(json.dumps(evidence,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--arm",choices=("prefix","final"))
    p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({w:d[-1] for w,d in panels().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm, and out required")
    else:run(a)
