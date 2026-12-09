"""Matched anchor-to-anchor neural role graph on naturally worded annotated rates."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
from audit_natural_rate_roles_v210 import scope,direct_cue
from experiment_queue import atomic

def metrics(rows,pred):
    c=Counter()
    for (t,positions,labels),est in zip(rows,pred,strict=True):
        assert len(est)==len(labels)
        c["questions"]+=1;c["exact"]+=tuple(est)==labels
        active=bool(sum(labels)); c["positive_questions"]+=active;c["exact_positive_questions"]+=active and tuple(est)==labels
        for p,y,x in zip(positions,labels,est,strict=True):
            c["tp"]+=y and x;c["fp"]+=not y and x;c["fn"]+=y and not x
            if y and not direct_cue(t,p):c["hard_positive"]+=1;c["hard_true_positive"]+=x
    return dict(c)

def fit(train,held,seed,arm,out):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=random.Random(seed)
    vocab={w:i+2 for i,w in enumerate(sorted({w for t,_,_ in train for w in t}))}
    def batch(rows):
        n=max(len(x[0]) for x in rows);m=max(len(x[1]) for x in rows)
        inp=torch.tensor([[vocab.get(w,1) for w in t]+[0]*(n-len(t)) for t,_,_ in rows])
        loc=torch.tensor([list(p)+[0]*(m-len(p)) for _,p,_ in rows])
        y=torch.tensor([list(l)+[0]*(m-len(l)) for _,_,l in rows])
        mask=torch.tensor([[True]*len(p)+[False]*(m-len(p)) for _,p,_ in rows])
        length=torch.tensor([len(t) for t,_,_ in rows])
        pseudo=torch.tensor([[next((j for j in range(p-1,-1,-1) if t[j]!="#"),p) for p in pp]+[0]*(m-len(pp)) for t,pp,_ in rows])
        return inp,loc,pseudo,length,y,mask
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.enc=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.q=nn.Linear(48,24);self.k=nn.Linear(48,24);self.v=nn.Linear(48,24)
            self.head=nn.Sequential(nn.Linear(72,32),nn.Tanh(),nn.Linear(32,1))
        def forward(self,inp,loc,other,length,mask):
            x=nn.utils.rnn.pack_padded_sequence(self.emb(inp),length,batch_first=True,enforce_sorted=False)
            h=nn.utils.rnn.pad_packed_sequence(self.enc(x)[0],batch_first=True)[0]
            rows=torch.arange(len(inp))[:,None]
            q=h[rows,loc]
            t=h[rows,other]
            a=torch.einsum("bid,bjd->bij",self.q(q),self.k(t))/(24**.5)
            a=a.masked_fill(torch.eye(loc.shape[1],dtype=torch.bool)[None,:,:]|(~mask[:,None,:]),-1e4)
            z=torch.einsum("bij,bjd->bid",a.softmax(-1),self.v(t))
            return self.head(torch.cat((q,z),-1)).squeeze(-1)
    model=Model()
    initial=sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    strong=[r for r in train if sum(r[2])]
    zero=[r for r in train if not sum(r[2])]
    pos_weight=torch.tensor(2.5)
    for _ in range(260):
        rows=rng.sample(strong,12)+rng.sample(zero,12)
        inp,p,pseudo,n,y,mask=batch(rows)
        opt.zero_grad()
        s=model(inp,p,p if arm=="structured" else pseudo,n,mask)
        nn.functional.binary_cross_entropy_with_logits(s[mask],y[mask].float(),pos_weight=pos_weight).backward()
        opt.step()
    model.eval();scores={}
    with torch.inference_mode():
        for k, ds in (("fit",train),("held",held)):
            preds=[]
            for i in range(0,len(ds),32):
                inp,p,pseudo,n,y,mask=batch(ds[i:i+32])
                est=model(inp,p,p if arm=="structured" else pseudo,n,mask)>=0
                preds.extend(est[b,mask[b]].tolist() for b in range(len(inp)))
            scores[k]={"model":metrics(ds,preds),
                       "always_no_rate":metrics(ds,[[False]*len(r[1]) for r in ds]),
                       "cue_only":metrics(ds,[[direct_cue(r[0],p) for p in r[1]] for r in ds])}
    w=out.with_suffix(".pt");tmp=w.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),vocabulary=vocab,seed=seed,arm=arm),tmp);tmp.replace(w)
    return dict(scores=scores,seed=seed,arm=arm,updates=260,parameters=sum(x.numel() for x in model.parameters()),
                initialization_sha256=initial,weight_sha256=sha256(w.read_bytes()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=("structured","pseudo"),required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args()
    r,train,held=scope(a,include_rows=True)
    assert r["admitted"] and r["seal"]=="a71ec0fbc0cb4a9dc986c7a28dfb8d78f5df67676af47b61d6d5ab0abc53f7f3"
    atomic(a.out,dict(scope=r["seal"],**fit(train,held,a.seed,a.arm,a.out)))
