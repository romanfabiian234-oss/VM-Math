"""Train a shared quotient-candidate scorer; all runtime arithmetic is neural."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_neural_plan_execution import arithmetic
from learned_arithmetic_chain import P,VOCAB,save
from learned_decimal_division import HOLD,generator


def text(op):
    a=[1 if c=="@" else VOCAB[c] for c in P[op][0]]
    return torch.tensor(a+[0]*(6-len(a)))


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Linear(40,1,bias=False)

    def forward(self,residual,flag):
        # No index of the candidate and no identity of the divisor: weights
        # see only a learned carry class and learned residual-digit classes.
        a=F.one_hot(residual,10).float().flatten(-2)
        b=F.one_hot(flag,10).float()
        return self.score(torch.cat((a,b),-1)).squeeze(-1)


def training_labels(seed,step,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,65174]))
    d=rng.choice([k for k in range(1,100) if k not in HOLD],n)
    x=rng.integers(0,10*d)
    ground=x//d
    c=x[:,None]-d[:,None]*np.arange(10)
    # Ground-truth verified feature data is used in training only.
    carry=c//1000+1
    cy=c%1000
    digits=(cy[:,:,None]//np.asarray([1,10,100]))%10
    return tuple(torch.from_numpy(v) for v in (digits,carry,ground))


@torch.no_grad()
def run_digits(ranker,core,nums,divs):
    b,w=nums.shape
    nb=b*10
    idx=torch.arange(b)
    trial=torch.arange(10).expand(b,-1).reshape(nb)
    if divs.shape[-1] not in (2,3):
        raise ValueError("use two or three divisor digits")
    literal=F.pad(divs.flip(-1),(0,3-divs.shape[-1]))
    numerators=literal[:,None,:].expand(-1,10,-1).reshape(nb,3)
    factors=torch.zeros(nb,1,3,dtype=torch.long)
    factors[:,0,0]=trial
    mul_words=text(3).expand(nb,1,-1)
    sub_words=text(1).expand(nb,1,-1)
    product,mc,_=core(numerators,factors,mul_words)
    qprod=product[:,0].argmax(-1).reshape(b,10,3)
    product_valid=mc[:,0,-1].argmax(-1).reshape(b,10)==1
    # The carry is a representation, not an integer computation.
    state=torch.zeros(b,2,dtype=torch.long)
    valid=torch.ones(b,dtype=torch.bool)
    words=[]
    for digit in nums.unbind(1):
        concat=torch.cat((digit[:,None],state),1)
        lhs=concat[:,None,:].expand(-1,10,-1).reshape(nb,3)
        rem,c,_=core(lhs,qprod.reshape(nb,1,3),sub_words)
        residual=rem[:,0].argmax(-1).reshape(b,10,3)
        flag=c[:,0,-1].argmax(-1).reshape(b,10)
        logits=ranker(residual,flag)
        selected=logits.argmax(-1)
        picked=residual[idx,selected]
        valid&=product_valid[idx,selected]&(flag[idx,selected]==1)&(picked[:,2]==0)
        state=picked[:,:2]
        words.append(selected)
    return torch.stack(words,1),state.flip(-1),valid


def eval(ranker,core):
    panels={}
    for j,(tag,width,kind) in enumerate((
           ("same",5,"seen"),("single",5,"single"),("single_long",12,"single"),
           ("longer",8,"seen"),("longest",12,"seen"),("held_divisor",5,"new"),
           ("held_divisor_long",12,"new"))):
        x,d,q,r=generator(np.random.default_rng(543818+j),704,width,kind)
        a,b,f=[],[],[]
        for n,m in zip(x.split(80),d.split(80),strict=True):
            u,v,ok=run_digits(ranker,core,n,m)
            a.append(u);b.append(v);f.append(ok)
        answer,carry,valid=(torch.cat(k) for k in (a,b,f))
        exact_q=(answer==q).all(-1)
        exact_r=(carry==r[:,-1]).all(-1)
        divisible=(r[:,-1]==0).all(-1)
        claimed=(carry==0).all(-1)&valid
        panels[tag]=dict(n=len(q),both_exact=int((exact_q&exact_r&valid).sum()),rejected=int((~valid).sum()),
                         quotient_exact=int((exact_q&valid).sum()),
                         false_exact=int((~divisible&claimed).sum()))
    return panels


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    model=Ranker()
    core=arithmetic(a.arithmetic)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.001)
    contract=dict(seed=a.seed,batch=a.batch,version=1,base_sha256=sha256(a.arithmetic.read_bytes()).hexdigest())
    step=0
    history=[]
    if a.resume:
        b=torch.load(out/"resume.pt",weights_only=True,map_location="cpu")
        if b["contract"]!=contract or b["step"]>=a.steps:
            raise ValueError("checkpoint contract mismatch")
        model.load_state_dict(b["model"]);opt.load_state_dict(b["optimizer"])
        step,history=b["step"],b["history"]
    elif (out/"resume.pt").exists():
        raise FileExistsError(out)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        d,c,y=training_labels(a.seed,j,a.batch)
        w=F.cross_entropy(model(d,c),y)
        opt.zero_grad(set_to_none=True)
        w.backward()
        opt.step()
        if j%200==0 or j==a.steps:
            history.append([j,float(w.detach())])
            save(out/"resume.pt",dict(model=model.state_dict(),optimizer=opt.state_dict(),
                                     step=j,history=history,contract=contract))
            print(json.dumps(dict(step=j,loss=history[-1][1])),flush=True)
    spent=time.process_time()-cpu
    elapsed=time.perf_counter()-wall
    ev=time.perf_counter()
    r=eval(model,core)
    weights=out/"weights.npz"
    np.savez_compressed(weights,**{k:x.detach().numpy() for k,x in model.state_dict().items()},
                        metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    result=dict(**contract,steps=a.steps,parameters=sum(x.numel() for x in model.parameters()),
                history=history,holdout=r,train_wall_seconds=elapsed,train_cpu_seconds=spent,
                evaluation_wall_seconds=time.perf_counter()-ev,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_sha256=sha256(weights.read_bytes()).hexdigest())
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--steps",type=int,default=8000)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=24000 or not 1<=a.threads<=6 or not 8<=a.batch<=384:
        p.error("invalid local CPU budget")
    print(json.dumps(run(a),indent=2))
