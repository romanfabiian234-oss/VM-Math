"""Neural quotient and remainder. Local inference is learned, not divmod."""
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
from learned_arithmetic_chain import save
from learned_digit_chain import hard


HOLD=(13,17,23,29,37,43,61,79,83,97)


def generator(r,n,width,mode):
    pool=(list(range(1,10)) if mode=="single" else list(HOLD) if mode=="new" else
          [k for k in range(1,100) if k not in HOLD])
    d=r.choice(pool,n)
    maximum=10**width
    z=r.integers(0,maximum,n,dtype=np.int64)
    # Half of each panel admits an exact integer quotient; the other
    # half uses a random input rather than excluding divisible examples.
    take=r.random(n)<.5
    z=np.where(take,(z//d)*d,z)
    power=10**np.arange(width-1,-1,-1,dtype=np.int64)
    a=(z[:,None]//power)%10
    carry=np.zeros(n,np.int64)
    ans=[]
    labels=[]
    for x in a.T:
        u=carry*10+x
        ans.append(u//d)
        carry=u%d
        labels.append(np.stack((carry//10,carry%10),-1))
    q=np.stack(ans,1)
    r2=np.stack(labels,1)
    assert np.array_equal(q@power,z//d) and np.array_equal(carry,z%d)
    return tuple(torch.from_numpy(v) for v in (a,np.stack((d//10,d%10),-1),q,r2))


class Division(nn.Module):
    def __init__(self,d,arm):
        super().__init__()
        self.arm=arm
        self.initial=nn.Linear(20,d)
        self.emb=nn.Linear(30,d)
        if arm=="direct":
            self.cell=nn.GRUCell(d,d)
        else:
            self.cell=nn.Sequential(nn.Linear(d+20,d),nn.GELU(),nn.Linear(d,d),nn.GELU())
        self.read=nn.Linear(d,30)

    def forward(self,a,d,*,labels=None,force=0.):
        k=F.one_hot(d,10).float().flatten(1)
        h=self.initial(k)
        state=k.new_zeros((len(a),2,10))
        state[:,:,0]=1
        bank=[]
        for j,x in enumerate(a.unbind(1)):
            v=self.emb(torch.cat((F.one_hot(x,10).float(),k),-1))
            h=self.cell(v,h) if self.arm=="direct" else self.cell(torch.cat((v,state.flatten(1)),1))
            logits=self.read(h).reshape(len(a),3,10)
            bank.append(logits)
            if self.arm=="remainder":
                state=hard(logits[:,1:])
                if labels is not None and force:
                    g=F.one_hot(labels[:,j],10).float()
                    state=torch.where(torch.rand((len(a),1,1))<force,g,state)
        return torch.stack(bank,1)


@torch.no_grad()
def evaluate(net):
    net.eval()
    panels={}
    for j,(tag,width,kind) in enumerate((
           ("same",5,"seen"),("single",5,"single"),("single_long",12,"single"),
           ("longer",8,"seen"),("longest",12,"seen"),("held_divisor",5,"new"),
           ("held_divisor_long",12,"new"))):
        x,d,q,r=generator(np.random.default_rng(543818+j),704,width,kind)
        z=torch.cat([net(a,b).argmax(-1) for a,b in zip(x.split(128),d.split(128),strict=True)])
        oq=(z[:,:,0]==q).all(-1)
        rem=(z[:,-1,1:]==r[:,-1]).all(-1)
        div=(r[:,-1]==0).all(-1)
        says_div=(z[:,-1,1:]==0).all(-1)
        panels[tag]=dict(n=len(x),both_exact=int((oq&rem).sum()),quotient_exact=int(oq.sum()),
                         correct_decision=int((div==says_div).sum()),
                         false_exact=int((~div&says_div).sum()))
    return panels


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    f=Division(a.width,a.arm)
    opt=torch.optim.AdamW(f.parameters(),lr=.002)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    state=out/"resume.pt"
    config=dict(arm=a.arm,seed=a.seed,batch=a.batch,width=a.width,version=1)
    step=0
    history=[]
    if a.resume:
        b=torch.load(state,weights_only=True,map_location="cpu")
        if b["contract"]!=config or b["step"]>=a.steps:
            raise ValueError("incompatible checkpoint")
        f.load_state_dict(b["model"])
        opt.load_state_dict(b["optimizer"])
        step,history=b["step"],b["history"]
    elif state.exists():
        raise FileExistsError(state)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([901311,a.seed,j]))
        torch.manual_seed(340*j+a.seed)
        width=int(rng.integers(2,6))
        # An explicit part of the experiment balances one- and two-digit divisors.
        pool="single" if j%3==0 else "seen"
        x,d,q,r=generator(rng,a.batch,width,pool)
        force=max(0.,.8*(1-j/2400)) if a.arm=="remainder" else 0.
        z=f(x,d,labels=r,force=force)
        lq=F.cross_entropy(z[:,:,0].reshape(-1,10),q.flatten())
        if a.arm=="direct":
            lr=F.cross_entropy(z[:,-1,1:].reshape(-1,10),r[:,-1].flatten())
        else:
            lr=F.cross_entropy(z[:,:,1:].reshape(-1,10),r.flatten())
        loss=lq+lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(f.parameters(),1.)
        opt.step()
        if j%200==0 or j==a.steps:
            history.append([j,float(loss.detach())])
            save(state,dict(model=f.state_dict(),optimizer=opt.state_dict(),contract=config,
                            step=j,history=history))
            print(json.dumps(dict(step=j,loss=history[-1][1],arm=a.arm)),flush=True)
    spent=time.process_time()-cpu
    elapsed=time.perf_counter()-wall
    results=evaluate(f)
    w=out/"weights.npz"
    np.savez_compressed(w,**{k:v.detach().numpy() for k,v in f.state_dict().items()},
                       metadata=np.asarray(json.dumps(config,sort_keys=True)))
    result=dict(**config,steps=a.steps,held_divisors=HOLD,history=history,holdout=results,
                wall_seconds=elapsed,cpu_seconds=spent,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                parameters=sum(p.numel() for p in f.parameters()),sha256_weights=sha256(w.read_bytes()).hexdigest())
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("direct","remainder"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=10000)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--width",type=int,default=72)
    p.add_argument("--batch",type=int,default=192)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not (1<=a.steps<=30000 and 1<=a.threads<=6 and 12<=a.width<=256 and 8<=a.batch<=384):
        p.error("invalid local CPU budget")
    print(json.dumps(run(a),indent=2))
