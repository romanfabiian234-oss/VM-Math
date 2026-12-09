"""Train/test human binary factuality, lexical predicate hidden."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random,re
from audit_uds_factuality_v227 import build
from experiment_queue import atomic,read
MARK="<event>"
NEG={"not","n't","n’t","never","no","neither","cannot","none"}
def text(t,target):
    return tuple(MARK if i==target else re.sub(r"\d+","<num>",x.lower()) for i,x in enumerate(t))
def scrub(z,target):
    s=iter(sorted(x for i,x in enumerate(z) if i!=target))
    return tuple(MARK if i==target else next(s) for i in range(len(z)))
def measure(rows,out):
    c=Counter()
    for (tok,i,_lemma,y),p in zip(rows,out,strict=True):
        c[f"total_{y}"]+=1;c[f"correct_{y}"]+=int(p==y)
    ds=(c["total_0"],c["total_1"])
    return dict(c,balanced=sum(c[f"correct_{i}"]/n for i,n in enumerate(ds))/2 if min(ds)>0 else None)
def train(a,s):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    rows={k:[(text(t,i),i,lemma,y) for _,t,i,lemma,y in v] for k,v in s.items()}
    known={x[2] for x in rows["train"]}
    vocab={x:i+2 for i,x in enumerate(sorted({q for t,_,_,_ in rows["train"] for q in t}))}
    def batch(seq):
        t=[scrub(t,i) if a.arm=="sorted" else t for t,i,_,_ in seq]
        n=max(map(len,t))
        idx=torch.tensor([[vocab.get(p,1) for p in z]+[0]*(n-len(z)) for z in t])
        return idx,torch.tensor(list(map(len,t))),torch.tensor([r[1] for r in seq]),torch.tensor([r[3] for r in seq]).float()
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.enc=nn.GRU(24,32,batch_first=True,bidirectional=True)
            self.head=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        def forward(self,t,n,i):
            p=nn.utils.rnn.pack_padded_sequence(self.emb(t),n,batch_first=True,enforce_sorted=False)
            z=nn.utils.rnn.pad_packed_sequence(self.enc(p)[0],batch_first=True)[0]
            return self.head(z[torch.arange(len(z)),i]).squeeze(-1)
    net=M();init=sha256(b"".join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    aa,bb=([x for x in rows["train"] if x[3]==y] for y in (0,1))
    for _ in range(320):
        sample=rng.sample(aa,16)+rng.sample(bb,16)
        z,n,i,y=batch(sample);opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(z,n,i),y).backward();opt.step()
    net.eval()
    def pred(rows):
        out=[]
        with torch.inference_mode():
            for k in range(0,len(rows),48):
                x,n,i,y=batch(rows[k:k+48])
                out.extend((net(x,n,i)>=0).tolist())
        return out
    test=rows["test"];y=pred(test)
    z=[(r,v) for r,v in zip(test,y) if r[2] not in known]
    u,v=zip(*z) if z else ([],[])
    def heuristic(r):
        t,i,*_=r;return not any(w in NEG for w in t[max(0,i-4):i+5])
    out=dict(test=measure(test,y),unseen_lemma=measure(u,v),
             local_negation=measure(test,[heuristic(r) for r in test]),always_positive=measure(test,[True]*len(test)))
    path=a.out.with_suffix(".pt");tmp=path.with_suffix(".tmp")
    torch.save(dict(model=net.state_dict(),vocabulary=vocab,seed=a.seed,arm=a.arm),tmp)
    tmp.replace(path)
    return dict(arm=a.arm,seed=a.seed,results=out,parameters=sum(x.numel() for x in net.parameters()),initialization_sha256=init,
                weight_sha256=sha256(path.read_bytes()).hexdigest(),updates=320)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("archive","train","dev","test","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--arm",choices=("ordered","sorted"),required=True);p.add_argument("--seed",type=int,choices=(37,83),required=True)
    a=p.parse_args()
    r,source=build(a,include=True)
    assert r["broad_admitted"] and r==read(a.out.with_name("v227-uds-factuality-scope.json"))
    atomic(a.out,dict(seals={k:x["seal"] for k,x in r["splits"].items()},**train(a,source)))
