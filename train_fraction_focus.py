"""Compare learned focus pooling with final-state pooling on paired reading conditions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_fraction_word_router import SUB,REJECT,one,packed,words,vocabulary

STEPS=920
AFTER_FIT=(
    "Show the answer and your reasoning.",
    "Write your thinking and check it.",
    "Explain how you know.",
    "Check your result. Then show your work.",
)
AFTER_HELD=(
    "Explain or show your reasoning.",
    "Could you explain the strategy you used?",
    "Use a picture or write a short explanation.",
    "Tell a partner the method. Which detail was important?",
)


class FocusRouter(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.emb=nn.Embedding(len(vocabulary()),48,padding_idx=0)
        self.gru=nn.GRU(48,48,batch_first=True)
        self.focus=nn.Linear(48,1)
        self.kind=nn.Linear(48,3)
        self.roles=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,2))

    def details(self,x,pos,n):
        h,_=self.gru(self.emb(x))
        focus=self.focus(h).squeeze(2)
        valid=torch.arange(x.shape[1])[None,:]<n[:,None]
        focus=focus.masked_fill(~valid,-1e4)
        i=torch.arange(len(x))
        if self.mode=="focus":
            pooled=(focus.softmax(1)[:,:,None]*h).sum(1)
        else:
            pooled=h[i,n-1]
        q=h[i[:,None],pos]
        return self.kind(pooled),self.roles(torch.cat((pooled[:,None,:].expand(-1,2,-1),q),-1)).transpose(1,2),focus

    def forward(self,x,pos,n):
        z,r,_=self.details(x,pos,n)
        return z,r


def extend(row,after):
    s,tag,role=row
    end=len(words(s))-1
    return (s+(" "+after if after else ""),tag,role,end)


def freeze():
    out={}
    for name,seed,held in (("novel_instances",689141,False),("novel_structure",689142,True)):
        rng=np.random.default_rng(seed)
        raw=[one(rng,i%3,held=held) for i in range(768)]
        bare=[extend(x,"") for x in raw]
        suff=[extend(x,AFTER_HELD[i%len(AFTER_HELD)]) for i,x in enumerate(raw)]
        out[name+":bare"]=bare
        out[name+":suffix"]=suff
    return out


def checksums(rows):
    h=lambda a:sha256(json.dumps(a,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(rows),inputs=h([r[0] for r in rows]),labels=h([r[1:] for r in rows]))


def batch(raw):
    return *packed([r[:3] for r in raw]),torch.tensor([r[3] for r in raw])


@torch.inference_mode()
def stats(net,data):
    x,p,n,y,r,a=batch(data)
    z,seats,focus=net.details(x,p,n)
    k=z.argmax(1);pred=seats.argmax(2)
    choices=torch.where(y==REJECT,True,
                         torch.where(y==SUB,pred.eq(r).all(1),pred[:,0].ne(pred[:,1])))
    all_good=k.eq(y)&choices
    return dict(n=len(data),full=int(all_good.sum()),proper_kind=int(k.eq(y).sum()),
                focus=int(focus.argmax(1).eq(a).sum()),reject=int((all_good&y.eq(REJECT)).sum()),
                op_distribution=k.bincount(minlength=3).tolist(),seal=checksums(data))


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=FocusRouter(c.arm);opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(a.numel() for a in m.parameters()),
        vocab_sha256=sha256(json.dumps(vocabulary(),sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("changed focus contract")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    wall,cpu=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([689120,c.seed,step]))
        raw=[]
        for i in range(48):
            row=one(rng,i%3)
            tail=AFTER_FIT[int(rng.integers(len(AFTER_FIT)))] if rng.random()<.55 else ""
            raw.append(extend(row,tail))
        x,pos,n,y,r,a=batch(raw);t,b,q=m.details(x,pos,n)
        k=y!=REJECT
        kind=F.cross_entropy(t,y);ptr=F.cross_entropy(b[k].reshape(-1,2),r[k].flatten()); foc=F.cross_entropy(q,a)
        loss=kind+.45*ptr+.35*foc
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%92==0:
            history.append(dict(step=step,kind=float(kind.detach()),roles=float(ptr.detach()),focus=float(foc.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    rs={k:stats(m.eval(),d) for k,d in freeze().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w)
    record=dict(config=cfg,results=rs,weights_sha256=sha256(w.read_bytes()).hexdigest(),history=history,
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("focus","final"));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    c=p.parse_args()
    if c.print_seals:print(json.dumps({k:checksums(d) for k,d in freeze().items()},indent=2))
    elif None in (c.seed,c.arm,c.out):p.error("seed, arm, out required")
    else:run(c)
