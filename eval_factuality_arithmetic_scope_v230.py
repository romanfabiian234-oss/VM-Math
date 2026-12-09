"""Probe cross-domain transfer of learned factuality with a marked arithmetic event."""
import argparse
from collections import Counter
from hashlib import sha256
import json,random,re
from pathlib import Path
from experiment_queue import atomic,read
from train_uds_factuality_v228 import MARK,NEG,text,scrub
NAMES=("Elsie","Kian","Lara","Tolu","Cato","Peri","Navi","Sima","Hale","Alec","Rona","Luca")
VERBS=("ship","deliver","transfer","donate")
CUES=("auditor","report","inventory","review","notes")

def make():
    rng=random.Random(23001);results={}
    for case in ("local","crossed"):
        rows=[]
        for g in range(80):
            d,r,clerk=rng.sample(NAMES,3)
            v=rng.choice(VERBS);n=rng.randrange(2,86);u=rng.choice(("bundles","crates","tins","badges"))
            intro=f"The {rng.choice(CUES)} confirmed that "
            body=f" {v} {n} {u} to {r}"
            if case=="local":
                pos=intro+f"{d} did"+body+"."
                neg=intro+f"{d} did not"+body+"."
            else:
                tail=f" and that {clerk} did"
                pos=intro+f"{d} did"+body+tail+" not sign the receipt."
                neg=intro+f"{d} did not"+body+tail+" sign the receipt."
            items=[]
            for s,y in ((neg,0),(pos,1)):
                raw=re.findall(r"[a-z]+|\d+|[^\w\s]",s.lower())
                assert raw.count(v)==1
                idx=raw.index(v)
                items.append((text(raw,idx),idx,y))
            if case=="crossed":assert Counter(items[0][0])==Counter(items[1][0])
            rows.append(tuple(items))
        results[case]=rows
    return results

def score(a,panels):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    w=a.root/f"v228-uds-factuality-{a.arm}-{a.seed}.pt"
    sha=sha256(w.read_bytes()).hexdigest()
    assert sha==read(w.with_suffix(".json"))["weight_sha256"]
    saved=torch.load(w,weights_only=True,map_location="cpu");assert (saved["seed"],saved["arm"])==(a.seed,a.arm)
    vocab=saved["vocabulary"]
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
    net=M();net.load_state_dict(saved["model"],strict=True);net.eval()
    result={}
    with torch.inference_mode():
        for k,examples in panels.items():
            q=Counter()
            for j in range(0,len(examples),16):
                rr=[r for g in examples[j:j+16] for r in g]
                t=[scrub(x,i) if a.arm=="sorted" else x for x,i,_ in rr]
                n=max(map(len,t))
                x=torch.tensor([[vocab.get(w,1) for w in z]+[0]*(n-len(z)) for z in t])
                p=(net(x,torch.tensor(list(map(len,t))),torch.tensor([z[1] for z in rr]))>=0).tolist()
                flags=[]
                for (raw,i,y),guess in zip(rr,p):
                    q[f"total_{y}"]+=1;q[f"correct_{y}"]+=guess==y
                    near=not any(w in NEG for w in raw[max(0,i-4):i+5])
                    q[f"negation_{y}"]+=near==y
                    flags.append((guess==y,near==y))
                for u,v in zip(flags[::2],flags[1::2]):
                    q["pairs"]+=1;q["both_correct"]+=u[0] and v[0];q["negation_both"]+=u[1] and v[1]
            result[k]=q
    return dict(seed=a.seed,arm=a.arm,weight_sha256=sha,results=result,
                scope=sha256(json.dumps(panels).encode()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--arm",choices=("ordered","sorted"),required=True)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();atomic(a.out,score(a,make()))
