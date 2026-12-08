"""Learn independent question intent and story compatibility; compare identical weights."""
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
from train_fraction_focus import extend
from train_fraction_question_diversity import assemble,PATTERNS,V,SUFFIX,pack
from train_fraction_word_router import ADD,SUB,REJECT

STEPS=1120


def make(seed,kind,valid,s,q,order,mode=0,suffix=None):
    rng=np.random.default_rng(seed)
    swapped=int(np.random.default_rng(seed).integers(2))
    left,right=("<b>","<a>") if swapped else ("<a>","<b>")
    a,b=(left,right) if order==0 else (right,left)
    category=("combine","compare","multiply")[kind] if valid else "scope"
    tail=SUFFIX[seed%len(SUFFIX)] if suffix is None else suffix
    phrase,*_=assemble(rng,category,s,q,order=order,scope=mode,post="")
    story=phrase.split(" <break> ")[0]
    question=PATTERNS[kind][q].format(a=a,b=b)
    roles=([0,1] if order==0 else [1,0]) if kind==SUB else [0,1]
    rec=extend((story+" <break> "+question,kind if valid else REJECT,roles),tail)
    return (*rec,kind,int(valid))


class Factor(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(V),48,padding_idx=0)
        self.encoder=nn.GRU(48,48,batch_first=True)
        self.focus=nn.Linear(48,1)
        self.joint=nn.Linear(48,3)
        self.intent=nn.Linear(48,3)
        self.scope=nn.Linear(48,2)
        self.roles=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,2))

    def details(self,x,pos,n):
        i=torch.arange(len(x));time=torch.arange(x.shape[1])[None,:]
        where=(x==V["<break>"])
        # By the preprocessor contract there is exactly one observable question boundary.
        cut=where.long().argmax(1)
        h,_=self.encoder(self.emb(x))
        focus=self.focus(h).squeeze(-1).masked_fill(time>=n[:,None],-1e4)
        h_joint=(focus.softmax(1)[:,:,None]*h).sum(1)
        scope=self.scope(h[i,(cut-1).clamp_min(0)])
        offset=cut[:,None]+1+time
        valid=offset<n[:,None]
        ids=x.gather(1,offset.clamp_max(x.shape[1]-1)).masked_fill(~valid,0)
        qe,_=self.encoder(self.emb(ids))
        local_focus=self.focus(qe).squeeze(-1).masked_fill(~valid,-1e4)
        q=(local_focus.softmax(1)[:,:,None]*qe).sum(1)
        rank=self.roles(torch.cat((q[:,None,:].expand(-1,2,-1),h[i[:,None],pos]),-1)).transpose(1,2)
        return self.joint(h_joint),self.intent(q),scope,rank,focus,local_focus,cut


def batch(d):
    return *pack([r[:3] for r in d]),*(torch.tensor([r[j] for r in d]) for j in (3,4,5))


def freeze():
    p={}
    for name,seed,phase in (("in_domain",192672,0),("unseen_compatibility",192673,1),
                            ("novel_question",192674,2)):
        rng=np.random.default_rng(seed); rows=[]
        for j in range(384):
            ign=int(rng.integers(2**30))
            mode=(j//2)%2;order=(j//5)%2
            if phase==0:
                kind=j%3;good=j%4!=0
                if not good:kind=ADD
                q=int(rng.integers(4))
            else:
                kind=(j//3)%3 if phase==2 else (SUB if j%2 else REJECT)
                good=(j//7)%2==1
                q=int(rng.integers(6,8)) if phase==2 else int(rng.integers(4))
            rows.append(make(ign,kind,good,int(rng.integers(2)),q,order,mode))
        p[name]=rows
    r=np.random.default_rng(192675);twins=[]
    for j in range(192):
        seed=int(r.integers(2**30));kind=SUB if j%2 else ADD
        twins.extend(make(seed,kind,yes,j%2,j%4,(j//2)%2,mode=(j//3)%2) for yes in (True,False))
    p["compatibility_twins"]=twins
    return p


def seal(d):
    h=lambda z:sha256(json.dumps(z,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(d),inputs=h([r[0] for r in d]),labels=h([r[1:] for r in d]))


@torch.inference_mode()
def evaluate(m,d,paired=False):
    x,k,n,y,r,f,intent,valid=batch(d)
    j,i,s,z,p,q,c=m.details(x,k,n)
    joint=j.argmax(1); intent_out=i.argmax(1); scope_out=s.argmax(1)
    factor=torch.where(scope_out.eq(1),intent_out,REJECT)
    ptr=z.argmax(2)
    route=torch.where(y==ADD,ptr[:,0].ne(ptr[:,1]),torch.where(y==SUB,ptr.eq(r).all(1),True))
    out={}
    for tag,guess in (("joint",joint),("factor",factor)):
        ok=guess.eq(y)&route
        out[tag]=dict(full=int(ok.sum()),kind=int(guess.eq(y).sum()),accepted_correct=int((ok&y.ne(REJECT)).sum()),
                       false_rejections=int((guess.eq(REJECT)&y.ne(REJECT)).sum()),false_accepts=int((guess.ne(REJECT)&y.eq(REJECT)).sum()),
                       paired=int(ok.reshape(-1,2).all(1).sum()) if paired else None)
    return dict(**out,seal=seal(d),intent=int(intent_out.eq(intent).sum()),scope=int(scope_out.eq(valid).sum()),
                valid_inputs=int(valid.sum()),wanted_refusal=int(y.eq(REJECT).sum()))


def fit(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Factor();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,steps=STEPS,params=sum(x.numel() for x in m.parameters()),
        vocab_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        b=torch.load(cp,weights_only=True,map_location="cpu")
        if b["contract"]!=cfg or not 1<=b["step"]<=STEPS:raise ValueError("input contract changes")
        m.load_state_dict(b["model"]);opt.load_state_dict(b["optimizer"]);old=b["step"];history=b["history"]
    elif cp.exists():raise FileExistsError(cp)
    wall,cpu=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([192590,c.seed,step]))
        raw=[]
        for j in range(48):
            good=j%4!=3;kind=j%4 if good else ADD
            s,q=map(int,rng.integers(0,6,size=2));seed=int(rng.integers(2**30))
            raw.append(make(seed,kind,good,s,q,order=int(rng.integers(2)),mode=int(rng.integers(2))))
        x,ptr,n,y,r,f,w,v=batch(raw);j,i,s,z,g,l,cut=m.details(x,ptr,n)
        ok=y!=REJECT
        loss=(F.cross_entropy(j,y)+.55*F.cross_entropy(i,w)+.55*F.cross_entropy(s,v)+
              .45*F.cross_entropy(z[ok].reshape(-1,2),r[ok].flatten())+
              .15*F.cross_entropy(g,f)+.15*F.cross_entropy(l,f-cut-1))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%112==0:
            history.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    results={k:evaluate(m.eval(),d,paired=k.endswith("twins")) for k,d in freeze().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,results=results,history=history,weights_sha256=sha256(w.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    c=p.parse_args()
    if c.print_seals:print(json.dumps({k:seal(v) for k,v in freeze().items()},indent=2))
    elif None in (c.seed,c.out):p.error("seed and out required")
    else:fit(c)
