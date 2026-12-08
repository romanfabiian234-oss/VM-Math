"""Neural operand binding and action sequencing on annotated GSM8K train only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from learned_arithmetic_chain import save
from learned_gsm_baseline import Q,UNK,tokens,read,vocabulary,separate
from fractions import Fraction
from neural_trace_corpus import LITERAL
from neural_trace_corpus import annotation,Unresolved


OPS={"add":0,"sub":1,"mul":2,"div":3}
MENTIONS=18
LIMIT=10
WORDS=140


def split(path,*,include_records=False):
    raw=read(path,"train")
    vocab,d=vocabulary(raw)
    # Key uses only structure of verified labels: other rows with the same
    # operator/reuse pattern never go across this internal transfer split.
    sets={"train":[],"structural_holdout":[]}
    groups={k:set() for k in sets}
    records={k:[] for k in sets}
    for row in raw:
        question=row["question"]
        try:
            n,y=annotation(question,row["answer"])
        except Unresolved:
            continue
        if len(y)>=LIMIT:
            continue
        u=[Q,*[d.get(w,UNK) for w in tokens(question)]]
        if len(u)>WORDS:
            continue
        ix=[1+len(tokens(question[:i])) for i,_ in n]
        if len(ix)>MENTIONS or max(ix)>=len(u):
            continue
        variants=[]
        for t in y:
            left=tuple(i if i<len(n) else MENTIONS+i-len(n) for i in t.left_slots)
            right=tuple(i if i<len(n) else MENTIONS+i-len(n) for i in t.right_slots)
            variants.append((OPS[t.op],left,right))
        key="/".join(str(o)+str(int(any(s>=MENTIONS for s in l)))+str(int(any(s>=MENTIONS for s in r)))
                     for o,l,r in variants)
        digest=hashlib.sha256(key.encode()).digest()
        tag="structural_holdout" if digest[0]%5==0 else "train"
        groups[tag].add(key)
        sets[tag].append((u,ix,variants))
        if include_records:
            values=tuple(Fraction(m.group().replace(",","")) for m in LITERAL.finditer(question))
            if len(values)!=len(ix):
                raise ValueError("different lexical operand inventory")
            records[tag].append((values,Fraction(separate(row["answer"])[1])))
    assert not groups["train"]&groups["structural_holdout"]
    core=(vocab,sets,{k:len(g) for k,g in groups.items()})
    return (*core,records) if include_records else core


def batch(rows,ids):
    cases=[rows[i] for i in ids]
    cap=max(len(u) for u,_,_ in cases)
    steps=1+max(len(v) for _,_,v in cases)
    tok=np.zeros((len(ids),cap),np.int64)
    spans=np.zeros((len(ids),MENTIONS),np.int64)
    shown=np.zeros_like(spans,bool)
    op=np.full((len(ids),steps),-100,np.int64)
    l=np.zeros((len(ids),steps,MENTIONS+steps),bool)
    r=l.copy()
    for b,(u,p,v) in enumerate(cases):
        tok[b,:len(u)]=u
        spans[b,:len(p)]=p
        shown[b,:len(p)]=True
        for k,(o,x,y) in enumerate(v):
            op[b,k]=o
            l[b,k,list(x)]=1
            r[b,k,list(y)]=1
        op[b,len(v)]=4  # STOP
    return tuple(torch.from_numpy(x) for x in (tok,spans,shown,op,l,r))


def choice(z):
    p=z.softmax(-1)
    h=F.one_hot(z.argmax(-1),z.shape[-1]).to(z.dtype)
    return h+p-p.detach() if torch.is_grad_enabled() else h


class Planner(nn.Module):
    def __init__(self,v,d=96):
        super().__init__()
        self.emb=nn.Embedding(v,d,padding_idx=0)
        self.enc=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.op=nn.Linear(d,5)
        self.left=nn.Linear(d,d)
        self.right=nn.Linear(d,d)
        self.initial=nn.Linear(d,d)
        self.mix=nn.Sequential(nn.Linear(2*d+5,d),nn.GELU(),nn.Linear(d,d))
        self.update=nn.GRUCell(d,d)

    def forward(self,tok,positions,valid,steps):
        states,_=self.enc(self.emb(tok))
        context=(states*(tok!=0).unsqueeze(-1)).sum(1)/(tok!=0).sum(1,keepdim=True)
        b=torch.arange(len(tok))[:,None]
        bank=states[b,positions]
        h=self.initial(context)
        o,l,r=[],[],[]
        for j in range(steps):
            a=self.op(h)
            q=torch.einsum("bd,bkd->bk",self.left(h),bank).masked_fill(~valid,-1e4)
            s=torch.einsum("bd,bkd->bk",self.right(h),bank).masked_fill(~valid,-1e4)
            left_vec=torch.einsum("bk,bkd->bd",choice(q),bank)
            right_vec=torch.einsum("bk,bkd->bd",choice(s),bank)
            vec=self.mix(torch.cat((left_vec,right_vec,choice(a)),-1))
            h=self.update(vec,h)
            bank=torch.cat((bank,vec[:,None]),1)
            valid=F.pad(valid,(0,1),value=True)
            o.append(a)
            l.append(F.pad(q,(0,steps-j),value=-1e4))
            r.append(F.pad(s,(0,steps-j),value=-1e4))
        return torch.stack(o,1),torch.stack(l,1),torch.stack(r,1)


def loss(z,left,right,o,l,r):
    used=(0<=o)&(o<4)
    a=F.cross_entropy(z.flatten(0,1),o.flatten())
    if not bool(used.any()):
        return a
    def valid_nll(raw,gold):
        v,mask=raw[used],gold[used]
        return -(v.log_softmax(-1).masked_fill(~mask,-1e4).logsumexp(-1)).mean()
    return a+.6*(valid_nll(left,l)+valid_nll(right,r))


@torch.no_grad()
def measure(net,rows):
    net.eval()
    fn=Counter()
    for ids in np.array_split(np.arange(len(rows)),max(1,(len(rows)+63)//64)):
        tok,b,vis,o,l,r=batch(rows,ids)
        z,p,q=net(tok,b,vis,o.shape[1])
        a=z.argmax(-1)
        x=l.gather(-1,p.argmax(-1).unsqueeze(-1)).squeeze(-1)
        y=r.gather(-1,q.argmax(-1).unsqueeze(-1)).squeeze(-1)
        valid=(o>=0)&(o<4)
        called=(a==o)&x&y
        fn["matched_actions"]+=int((called&valid).sum())
        fn["actions"]+=int(valid.sum())
        fn["first_right"]+=int(called[:,0].sum())
        match=torch.where(valid,called,(a==4)|(o==-100))
        fn["full_and_stop"]+=int(match.all(-1).sum())
        fn["tasks"]+=len(ids)
    return fn


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    vocab,rows,group_counts=split(a.data)
    train=rows["train"]
    net=Planner(len(vocab))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    step=0
    hist=[]
    contract=dict(seed=a.seed,batch=a.batch,version=1)
    if a.resume:
        data=torch.load(root/"resume.pt",weights_only=True,map_location="cpu")
        old=data.get("contract",dict(seed=data["seed"],batch=32,version=1))
        if old!=contract or data["step"]>=a.steps:
            raise ValueError("incompatible checkpoint or no remaining steps")
        net.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        step,hist=data["step"],data["history"]
    elif (root/"resume.pt").exists():
        raise FileExistsError(root)
    start=time.perf_counter()
    cpu=time.process_time()
    net.train()
    for k in range(step+1,a.steps+1):
        g=np.random.default_rng(np.random.SeedSequence([a.seed,k,44189]))
        tok,b,valid,o,l,r=batch(train,g.integers(0,len(train),a.batch))
        v=loss(*net(tok,b,valid,o.shape[1]),o,l,r)
        opt.zero_grad(set_to_none=True)
        v.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if k%100==0 or k==a.steps:
            hist.append([k,float(v.detach())])
            save(root/"resume.pt",dict(model=net.state_dict(),optimizer=opt.state_dict(),step=k,
                                      seed=a.seed,history=hist,contract=contract))
            print(json.dumps({"step":k,"loss":hist[-1][1]}),flush=True)
    w,c=time.perf_counter()-start,time.process_time()-cpu
    weights=root/"weights.npz"
    np.savez_compressed(weights,**{k:v.detach().numpy() for k,v in net.state_dict().items()},vocab=np.asarray(vocab))
    out=dict(steps=a.steps,seed=a.seed,batch=a.batch,groups=group_counts,
             parameters=sum(p.numel() for p in net.parameters()),holdout=measure(net,rows["structural_holdout"]),
             train_probe=measure(net,train[:320]),wall_seconds=w,cpu_seconds=c,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=hist,
             weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    (root/"result.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=3200)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--seed",type=int,default=37)
    a=p.parse_args()
    if not 1<=a.steps<=16000 or not 8<=a.batch<=96 or not 1<=a.threads<=6:
        p.error("invalid CPU budget")
    print(json.dumps(run(a),indent=2))
