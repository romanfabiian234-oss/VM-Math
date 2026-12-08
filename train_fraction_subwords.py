"""Equal-size subword versus opaque lexical hashes on sequestered inflections."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_fraction_focus import checksums,extend
from train_fraction_question_diversity import STORY,UNITS,SUFFIX
from train_fraction_word_router import ADD,SUB,REJECT,packed,words

STEPS=680
B=509
K=8
Q={
  ADD:("combine the two amounts.", "find the sum of both amounts.", "what is obtained if both quantities are pooled?",
       "what amount results from combining the measurements?", "what is the summation of both amounts?",
       "what amount is obtained by pooling their measurements?", "what magnitude emerges if their portions are merged?"),
  SUB:("subtract the amount of {b} from the amount of {a}.", "find the excess of {a}'s amount over {b}'s amount.",
       "give the amount for {a} after removing the amount for {b}.",
       "what results after subtracting {b}'s amount from {a}'s?", "what is {a}'s overage relative to {b}'s?",
       "following the removal of {b}'s amount, how much of {a}'s amount remains?", "by what signed margin does {a} outstrip {b}?"),
  REJECT:("multiply the two amounts.", "what is the product of both amounts?", "give the quotient of the two amounts.",
          "what is obtained by multiplying their amounts?", "what are their amounts' products?",
          "give the quotients you can form from the two amounts.", "what scaling factor relates their measurements?")
}


def lexicon():
    t=" ".join(list(STORY[:4])+list(UNITS)+list(SUFFIX)+[q for v in Q.values() for q in v[:3]]+["<a> <b> <c> <q0> <q1> <q2> <break> belongs to the group"])
    return {w:i for i,w in enumerate(("<pad>","<unk>",*sorted(set(words(t))-{"<pad>","<unk>" })))}


V=lexicon()


@lru_cache(maxsize=12000)
def chunks(token,arm):
    stamp=f"^{token}$"
    base=[]
    for k in (3,4):
        for j in range(len(stamp)-k+1):base.append(stamp[j:j+k])
    if not base:base=[stamp]
    # Fixed equally-wide hashed representations; control intentionally shares
    # only accidental collisions, not substrings.
    if arm=="opaque":
        base=[f"word:{token}:{i}" for i in range(len(base))]
    selected=(base[:K//2]+base[-K//2:]) if len(base)>K else base
    v=[int.from_bytes(sha256(z.encode()).digest()[:4],"little")%B+1 for z in selected]
    return v+[0]*(K-len(v))


def sample(rng,kind,s,q,scope=None,order=None):
    swap=int(rng.integers(2));first,second=("<b>","<a>") if swap else ("<a>","<b>")
    unit=UNITS[int(rng.integers(6))]; v=unit
    op=kind
    if scope==0:v=UNITS[(UNITS.index(unit)+1)%6]
    if scope is not None:op=REJECT
    c=STORY[s].format(a=first,b=second,u=unit,v=v)
    if scope==1:c+=f" <c> had <q2> {unit}, which belongs to the group."
    rev=(int(rng.integers(2)) if order is None else order)
    a,b=(first,second) if not rev else (second,first)
    question=Q[kind][q].format(a=a,b=b)
    r=[1,0] if kind==SUB and rev else [0,1]
    return extend((c+" <break> "+question,op,r),SUFFIX[int(rng.integers(3))])


def panels():
    d={}
    for group,seed,opt in (("control_words",885901,(0,1,2)),("unseen_inflections",885902,(3,4,5)),
                            ("unrelated_forms",885903,(6,))):
        rng=np.random.default_rng(seed)
        rows=[]
        for j in range(768):
            k=(j%4)%3
            scope=(j//4)%2 if j%4==3 else None
            rows.append(sample(rng,k,int(rng.integers(4)),opt[int(rng.integers(len(opt)))],scope))
        d[group]=rows
    return d


def batch(rows,arm):
    a=packed([r[:3] for r in rows],V)
    chars=[]
    for r in rows:
        x=words(r[0]);chars.append([chunks(w,arm) for w in x]+[[0]*K]*(64-len(x)))
    return *a,torch.tensor([r[3] for r in rows]),torch.tensor(chars)


class Morph(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(V),40,padding_idx=0)
        self.pieces=nn.Embedding(B+1,24,padding_idx=0)
        self.merge=nn.Linear(64,48)
        self.enc=nn.GRU(48,48,batch_first=True)
        self.focus=nn.Linear(48,1)
        self.op=nn.Linear(48,3)
        self.slot=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,x,p,n,ch):
        g=self.pieces(ch).sum(2)/ch.ne(0).sum(2,keepdim=True).clamp_min(1)
        e=self.merge(torch.cat((self.emb(x),g),dim=-1))
        z,_=self.enc(e)
        w=self.focus(z).squeeze(-1).masked_fill(torch.arange(x.shape[1])[None]>=n[:,None],-1e4)
        h=(z*w.softmax(1)[:,:,None]).sum(1)
        loc=z[torch.arange(len(x))[:,None],p]
        return self.op(h),self.slot(torch.cat((h[:,None,:].expand(-1,2,-1),loc),dim=-1)).transpose(1,2),w


@torch.inference_mode()
def eval_one(net,rows,arm):
    x,p,n,y,r,g,c=batch(rows,arm);op,slot,q=net(x,p,n,c)
    t,z=op.argmax(1),slot.argmax(2)
    r_ok=torch.where(y==ADD,z[:,0].ne(z[:,1]),torch.where(y==SUB,z.eq(r).all(1),True))
    all_good=t.eq(y)&r_ok
    return dict(n=len(rows),exact=int(all_good.sum()),
                adds=int((all_good&y.eq(ADD)).sum()),subs=int((all_good&y.eq(SUB)).sum()),
                rejects=int((all_good&y.eq(REJECT)).sum()),reject_count=int(y.eq(REJECT).sum()),
                focus=int(q.argmax(1).eq(g).sum()),seal=checksums(rows))


def fit(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Morph();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(t.numel() for t in m.parameters()),
             vocab_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
             init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;hist=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("wrong continuation")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    wall,cpu=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([885811,c.seed,step]))
        data=[]
        for j in range(48):
            scope=int(rng.integers(2)) if j%4==3 else None
            data.append(sample(rng,j%4%3,int(rng.integers(4)),int(rng.integers(3)),scope))
        x,p,n,y,r,g,a=batch(data,c.arm);op,z,f=m(x,p,n,a);m0=y!=REJECT
        loss=F.cross_entropy(op,y)+.45*F.cross_entropy(z[m0].reshape(-1,2),r[m0].flatten())+.25*F.cross_entropy(f,g)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%68==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),history=hist,contract=cfg))
    rs={k:eval_one(m.eval(),d,c.arm) for k,d in panels().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,history=hist,results=rs,weights_sha256=sha256(w.read_bytes()).hexdigest(),
        wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("subword","opaque"));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:checksums(v) for k,v in panels().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("missing seed, arm or out")
    else:fit(a)
