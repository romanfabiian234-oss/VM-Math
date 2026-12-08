"""Factor scope/intent and compare two matched lexical encodings in one study."""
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
from train_fraction_focus import checksums
from train_fraction_subwords import Morph,V,batch,sample
from train_fraction_word_router import ADD,SUB,REJECT

STEPS=760


class Composed(Morph):
    def __init__(self):
        super().__init__()
        self.intent=nn.Linear(48,3)
        self.scope=nn.Linear(48,2)

    def read(self,x,p,n,ch):
        g=self.pieces(ch).sum(2)/ch.ne(0).sum(2,keepdim=True).clamp_min(1)
        e=self.merge(torch.cat((self.emb(x),g),dim=-1))
        h,_=self.enc(e)
        i=torch.arange(len(x));j=torch.arange(x.shape[1])[None]
        end=(x==V["<break>"]).long().argmax(1)
        focus=self.focus(h).squeeze(-1).masked_fill(j>=n[:,None],-1e4)
        global_h=(h*focus.softmax(1)[:,:,None]).sum(1)
        scope=self.scope(h[i,(end-1).clamp_min(0)])
        offset=j+end[:,None]+1
        valid=offset<n[:,None]
        q=e.gather(1,offset.clamp_max(x.shape[1]-1)[:,:,None].expand(-1,-1,e.shape[2]))
        query,_=self.enc(q.masked_fill(~valid[:,:,None],0))
        attention=self.focus(query).squeeze(-1).masked_fill(~valid,-1e4)
        intent_h=(query*attention.softmax(1)[:,:,None]).sum(1)
        loc=h[i[:,None],p]
        roles=self.slot(torch.cat((intent_h[:,None,:].expand(-1,2,-1),loc),-1)).transpose(1,2)
        return self.op(global_h),self.intent(intent_h),scope,roles,focus,attention,end


def row(seed,kind,style,shape,invalid=None,order=0):
    data=sample(np.random.default_rng(seed),kind,shape,style,scope=invalid,order=order)
    return (*data,kind,int(invalid is None))


def freeze():
    tests={}
    for group,seed,style,hold_scope in (
        ("known_combo",731020,(0,1,2),False),("novel_inflected_combo",731021,(3,4,5),True),
        ("novel_unrelated_combo",731022,(6,),True),
    ):
        pool=np.random.default_rng(seed);z=[]
        for j in range(384):
            tag=(j//4)%3
            disable=j%4==3 if not hold_scope else j%4>=2
            if disable and not hold_scope:tag=ADD
            z.append(row(int(pool.integers(2**30)),tag,style[j%len(style)],int(pool.integers(4)),
                         (j//6)%2 if disable else None,(j//5)%2))
        tests[group]=z
    rng=np.random.default_rng(731023);z=[]
    for j in range(192):
        c=int(rng.integers(2**30));tag=ADD if j%2==0 else SUB
        z.extend(row(c,tag,3+j%3,j%4,invalid,(j//2)%2) for invalid in (None,(j//5)%2))
    tests["inflected_compatibility_twins"]=z
    return tests


def batch2(raw,arm):
    return *batch([r[:4] for r in raw],arm),*(torch.tensor([r[k] for r in raw]) for k in (4,5))


@torch.inference_mode()
def audit(m,rows,arm,pairs=False):
    x,p,n,y,r,f,c,i,v=batch2(rows,arm)
    a,b,s,z,*_=m.read(x,p,n,c)
    j=a.argmax(1);ind=b.argmax(1);safe=s.argmax(1)
    factor=torch.where(safe==1,ind,REJECT)
    ptr=z.argmax(2)
    both=torch.where(y==ADD,ptr[:,0].ne(ptr[:,1]),torch.where(y==SUB,ptr.eq(r).all(1),True))
    result={}
    for mode,chosen in (("joint",j),("factor",factor)):
        ok=chosen.eq(y)&both
        result[mode]=dict(full=int(ok.sum()),false_accepts=int((chosen.ne(REJECT)&y.eq(REJECT)).sum()),
                          false_rejections=int((chosen.eq(REJECT)&y.ne(REJECT)).sum()),
                          paired=int(ok.reshape(-1,2).all(1).sum()) if pairs else None)
    return dict(**result,n=len(y),reject_gold=int(y.eq(REJECT).sum()),scope=int(safe.eq(v).sum()),
                intent=int(ind.eq(i).sum()),seal=checksums(rows))


def fit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=Composed();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=a.seed,arm=a.arm,steps=STEPS,params=sum(x.numel() for x in m.parameters()),
        vocab_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;hist=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("bad composition checkpoint")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,c=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([731714,a.seed,step]));raw=[]
        for j in range(48):
            bad=j%4==3;tag=ADD if bad else j%4
            raw.append(row(int(rng.integers(2**30)),tag,int(rng.integers(3)),int(rng.integers(4)),
                           int(rng.integers(2)) if bad else None,int(rng.integers(2))))
        x,p,n,y,r,f,h,it,va=batch2(raw,a.arm)
        gj,ir,sc,z,w,tq,end=m.read(x,p,n,h)
        ok=y.ne(REJECT)
        loss=(F.cross_entropy(gj,y)+.55*F.cross_entropy(ir,it)+.55*F.cross_entropy(sc,va)+
              .45*F.cross_entropy(z[ok].reshape(-1,2),r[ok].flatten())+
              .15*F.cross_entropy(w,f)+.15*F.cross_entropy(tq,f-end-1))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%76==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=hist))
    value={k:audit(m.eval(),v,a.arm,pairs=k.endswith("twins")) for k,v in freeze().items()}
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,history=hist,results=value,weights_sha256=sha256(w.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("opaque","subword"))
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:checksums(v) for k,v in freeze().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm and out are required")
    else:fit(a)
