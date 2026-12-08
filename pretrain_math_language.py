"""Pretrain a from-scratch bidirectional encoder on masked math-problem words."""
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
from learned_gsm_baseline import Q,UNK,read,tokens,vocabulary
from learned_trace_planner import WORDS
from mathqa_verified import ingest
from train_factor_planner import encode_packed


def text_key(q):
    return " ".join(tokens(q))


def prepare(gsm,mathqa):
    g=read(gsm,"train")
    v,bag=vocabulary(g)
    # The official GSM test is consulted only to keep matching questions out.
    ban={text_key(r["question"]) for r in read(gsm,"test")}
    all_rows={"train":[],"text_holdout":[]}
    seen=set()
    counts={}
    for source,rows in (("gsm",(r["question"] for r in g)),
                        ("mathqa",(r["Problem"] for k,rs in ingest(mathqa) if k=="train.json" for r in rs))):
        n=0
        for line in rows:
            key=text_key(line)
            if not key or key in seen or key in ban:
                continue
            w=[Q,*[bag.get(x,UNK) for x in key.split()]]
            if not 12<=len(w)<=WORDS:
                continue
            seen.add(key)
            test=sha256(key.encode()).digest()[0]>=245
            all_rows["text_holdout" if test else "train"].append(w)
            n+=1
        counts[source]=n
    return v,all_rows,counts


class WordEncoder(nn.Module):
    def __init__(self,v,w=96):
        super().__init__()
        self.emb=nn.Embedding(len(v),w,padding_idx=0)
        self.enc=nn.GRU(w,w//2,batch_first=True,bidirectional=True)
        self.mask=nn.Parameter(torch.zeros(w))
        self.mlp=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.LayerNorm(w))

    def forward(self,tok,idx):
        z=self.emb(tok)
        z=torch.where(idx[:,:,None],self.mask[None,None],z)
        h,_=encode_packed(self.enc,z,tok)
        return F.linear(self.mlp(h[idx]),self.emb.weight)


def make(ids,source,r):
    chosen=[source[i] for i in ids]
    width=max(map(len,chosen))
    x=np.zeros((len(chosen),width),np.int64)
    for i,s in enumerate(chosen):
        x[i,:len(s)]=s
    actual=x>=6
    mask=(r.random(x.shape)<.18)&actual
    for i in range(len(x)):
        if not mask[i].any():
            loc=np.flatnonzero(actual[i])
            if len(loc):
                mask[i,r.choice(loc)]=True
    return torch.from_numpy(x),torch.from_numpy(mask)


@torch.no_grad()
def report(net,rows):
    net.eval()
    r=np.random.default_rng(201779)
    ix=r.permutation(len(rows))[:640]
    c=n=0
    for b in np.array_split(ix,(len(ix)+31)//32):
        x,m=make(b,rows,r)
        q=net(x,m).argmax(-1)
        c+=int((q==x[m]).sum())
        n+=q.numel()
    return dict(correct_tokens=c,masked_tokens=n,questions=len(ix))


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    v,rows,c=prepare(a.gsm,a.mathqa)
    net=WordEncoder(v)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015)
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    contract=dict(version=1,seed=a.seed,batch=a.batch,mathqa_sha256=sha256(a.mathqa.read_bytes()).hexdigest())
    step=0
    hist=[]
    if a.resume:
        b=torch.load(root/"resume.pt",weights_only=True,map_location="cpu")
        if b["contract"]!=contract or b["step"]>=a.steps:
            raise ValueError("incompatible checkpoint")
        net.load_state_dict(b["model"])
        optimizer.load_state_dict(b["optimizer"])
        step,hist=b["step"],b["history"]
    elif (root/"resume.pt").exists():
        raise FileExistsError(root)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        r=np.random.default_rng(np.random.SeedSequence([81991,a.seed,j]))
        x,m=make(r.integers(0,len(rows["train"]),a.batch),rows["train"],r)
        l=F.cross_entropy(net(x,m),x[m])
        optimizer.zero_grad(set_to_none=True)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if j%100==0 or j==a.steps:
            hist.append([j,float(l.detach())])
            save(root/"resume.pt",dict(model=net.state_dict(),optimizer=optimizer.state_dict(),step=j,
                                       contract=contract,history=hist))
            print(json.dumps(dict(step=j,loss=hist[-1][1])),flush=True)
    elapsed,ct=time.perf_counter()-wall,time.process_time()-cpu
    w=root/"encoder.npz"
    np.savez_compressed(w,**{k:t.detach().numpy() for k,t in net.state_dict().items()
                            if k.startswith(("emb.","enc."))},vocab=np.asarray(v),
                        metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    r=dict(**contract,steps=a.steps,source_counts=c,training_questions=len(rows["train"]),
           held_questions=len(rows["text_holdout"]),tokens=report(net,rows["text_holdout"]),
           encoder_parameters=sum(x.numel() for n,x in net.named_parameters() if n.startswith(("emb.","enc."))),
           weights_sha256=sha256(w.read_bytes()).hexdigest(),train_wall_seconds=elapsed,train_cpu_seconds=ct,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=hist)
    (root/"result.json").write_text(json.dumps(r,indent=2)+"\n")
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--mathqa",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=15000 or not 1<=a.threads<=6 or not 8<=a.batch<=96:
        p.error("invalid local CPU budget")
    print(json.dumps(run(a),indent=2))
