"""Train balanced roles on sealed natural ASDiv fit vs equal-capacity token control."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from experiment_queue import atomic
from eval_cogcomp_syntax_transfer_v200 import tokens
from screen_natural_role_training_v201 import inspect
from signed_syntax_v198 import MARKERS,scrub

def run(parts,seed,arm,output):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=random.Random(seed)
    ds={k:[(tokens(text),target,values) for text,target,values in rows] for k,rows in parts.items()}
    vocab={w:i+2 for i,w in enumerate(sorted({w for x,_,_ in ds["fit"] for w in x}))}
    def batch(rows):
        seq=[scrub(x) if arm=="scrubbed" else x for x,_,_ in rows]
        width=max(map(len,seq))
        indices=torch.tensor([[vocab.get(w,1) for w in x]+[0]*(width-len(x)) for x in seq])
        pos=torch.tensor([[x.index(m) for m in MARKERS] for x in seq])
        sizes=torch.tensor(list(map(len,seq)))
        return indices,pos,sizes,torch.tensor([d for _,d,_ in rows])
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.rec=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.head=nn.Sequential(nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))
        def forward(self, idx,pos,size):
            x=nn.utils.rnn.pack_padded_sequence(self.emb(idx),size,batch_first=True,enforce_sorted=False)
            h=nn.utils.rnn.pad_packed_sequence(self.rec(x)[0],batch_first=True)[0]
            return self.head(h[torch.arange(len(idx))[:,None],pos]).squeeze(-1)
    model=Model()
    h=sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=0.003)
    ys=[[r for r in ds["fit"] if r[1]==y] for y in range(2)]
    for _ in range(200):
        ind,pos,size,target=batch(rng.sample(ys[0],12)+rng.sample(ys[1],12))
        opt.zero_grad()
        nn.functional.cross_entropy(model(ind,pos,size),target).backward()
        opt.step()
    model.eval()
    stats={}
    with torch.inference_mode():
        for key, rows in ds.items():
            ind,pos,size,target=batch(rows)
            est=model(ind,pos,size).argmax(1).tolist()
            correct=Counter(); totals=Counter(); answers=0
            for d,(_,label,vals) in zip(est,rows):
                correct[label]+=int(d==label);totals[label]+=1
                answers+=int(vals[d]-vals[1-d]==vals[label]-vals[1-label])
            assert sum(correct.values())==answers
            stats[key]=dict(ordered=correct,totals=totals,answers=answers,
                            balanced_accuracy=sum(correct[i]/totals[i] for i in range(2))/2,
                            in_vocab_tokens=sum(w in vocab for x,_,_ in rows for w in x),
                            tokens=sum(len(x) for x,_,_ in rows))
    ckpt=output.with_suffix(".pt");temp=ckpt.with_suffix(".partial")
    torch.save(dict(model=model.state_dict(),vocabulary=vocab,seed=seed,arm=arm),temp)
    temp.replace(ckpt)
    return dict(seed=seed,arm=arm,initialization_sha256=h,weight_sha256=sha256(ckpt.read_bytes()).hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()),updates=200,metrics=stats)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("asdiv","gsm-train","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=("native","scrubbed"),required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args()
    receipt,parts=inspect(a.asdiv,a.gsm_train,include_rows=True)
    assert receipt["admitted"] and receipt["receipt"]=="7d235052f832365608a0092c52d91371fa012dd9f70c165eb74bbd278995f390"
    result=run(parts,a.seed,a.arm,a.out)
    atomic(a.out,dict(scope=receipt["receipt"],**result))
