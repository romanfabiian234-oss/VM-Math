"""Scratch canonical joint full-plan predictor with matched frozen rate side features."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import random
from audit_dmath_closed_plans_v212 import scope
from audit_grounded_dag_v79 import execute_neural, tree
from audit_natural_rate_roles_v210 import tokens
from experiment_queue import atomic,read

ORDERS=tuple(permutations(range(3)))
INNER=("add","sub","mul")
OUTER=(("add",True),("sub",True),("sub",False),("mul",True))
VALID=tuple(not(i>j and y in (0,2)) for i,j,k in ORDERS for y in range(3) for _ in OUTER)
def encode_path(path):
    op,l,r=path[0]
    assert l[0]==r[0]=="raw"
    a,x,y=path[1]
    b=x[0]=="step"
    rem=y if b else x
    assert rem[0]=="raw"
    i=ORDERS.index((l[1],r[1],rem[1]))*12+INNER.index(op)*4+OUTER.index((a,b))
    assert VALID[i]
    return i
def decode_path(i):
    p,ii=divmod(i,12);a,b=divmod(ii,4)
    x,y,z=ORDERS[p];op,left=OUTER[b]
    u,v=(("step",0),("raw",z)) if left else (("raw",z),("step",0))
    return [(INNER[a],("raw",x),("raw",y)),(op,u,v)]
def make_rate(root,seed):
    import torch
    from torch import nn
    class Model(nn.Module):
        def __init__(self,n):
            super().__init__()
            self.emb=nn.Embedding(n,24,padding_idx=0)
            self.enc=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.q=nn.Linear(48,24);self.k=nn.Linear(48,24);self.v=nn.Linear(48,24)
            self.head=nn.Sequential(nn.Linear(72,32),nn.Tanh(),nn.Linear(32,1))
        def forward(self,idx,loc,pseudo,length):
            x=nn.utils.rnn.pack_padded_sequence(self.emb(idx),length,batch_first=True,enforce_sorted=False)
            h=nn.utils.rnn.pad_packed_sequence(self.enc(x)[0],batch_first=True)[0]
            rows=torch.arange(len(idx))[:,None]
            q,t=h[rows,loc],h[rows,pseudo]
            a=torch.einsum("bid,bjd->bij",self.q(q),self.k(t))/(24**.5)
            a=a.masked_fill(torch.eye(3,dtype=torch.bool)[None,:,:],-1e4)
            z=torch.einsum("bij,bjd->bid",a.softmax(-1),self.v(t))
            return self.head(torch.cat((q,z),-1)).squeeze(-1).sigmoid()
    w=root/f"v211-natural-rate-pseudo-{seed}.pt"
    h=sha256(w.read_bytes()).hexdigest()
    assert h==read(w.with_suffix(".json"))["weight_sha256"]
    v=torch.load(w,weights_only=True,map_location="cpu")
    assert (v["seed"],v["arm"])==(seed,"pseudo")
    vocab=v["vocabulary"]; m=Model(len(vocab)+2);m.load_state_dict(v["model"]);m.eval()
    def score(prompts):
        all_scores=[]
        with torch.inference_mode():
            for t in range(0,len(prompts),32):
                rows=prompts[t:t+32]
                n=max(map(len,rows));length=torch.tensor(list(map(len,rows)))
                idx=torch.tensor([[vocab.get(x,1) for x in r]+[0]*(n-len(r)) for r in rows])
                physical=[tuple(j for j,x in enumerate(r) if x=="#") for r in rows]
                assert all(len(p)==3 for p in physical)
                pseudo=[tuple(next((j for j in range(p-1,-1,-1) if r[j]!="#"),p) for p in pp)
                        for r,pp in zip(rows,physical)]
                all_scores.extend(m(idx,torch.tensor(physical),torch.tensor(pseudo),length).tolist())
        return all_scores
    return score,h

def train(a,ds):
    import torch
    from torch import nn
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    scorer,rates_sha=make_rate(a.root,a.seed)
    data={};cue=Counter()
    for split,rows in ds.items():
        tt=[tokens(r[1]) for r in rows]
        ss=scorer(tt)
        enriched=[]
        for ix,(row,seq,feature) in enumerate(zip(rows,tt,ss,strict=True)):
            loc=tuple(j for j,x in enumerate(seq) if x=="#");assert len(loc)==3
            shift=1+int(sha256(" ".join(seq).encode()).hexdigest()[:8],16)%2
            form=feature if a.arm=="predicted" else feature[shift:]+feature[:shift] if a.arm=="rotated" else [0.0]*3
            e=encode_path(row[3]);assert decode_path(e)==row[3]
            cue[f"{split}_any_score_ge_half"]+=any(x>=.5 for x in feature)
            enriched.append((seq,loc,form,e,row))
        data[split]=enriched
    vocab={w:i+2 for i,w in enumerate(sorted({x for r in data["train"] for x in r[0]}))}
    torch.manual_seed(a.seed);rng=random.Random(a.seed)
    order=torch.tensor(ORDERS)
    illegal=torch.tensor([not x for x in VALID])
    def batch(rows):
        n=max(len(r[0]) for r in rows)
        idx=torch.tensor([[vocab.get(w,1) for w in t]+[0]*(n-len(t)) for t,*_ in rows])
        pos=torch.tensor([r[1] for r in rows]);v=torch.tensor([r[2] for r in rows])
        length=torch.tensor([len(r[0]) for r in rows]);label=torch.tensor([r[3] for r in rows])
        return idx,pos,v,length,label
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,32,padding_idx=0)
            self.enc=nn.GRU(32,32,batch_first=True,bidirectional=True)
            self.head=nn.Sequential(nn.Linear(64*4+3,72),nn.Tanh(),nn.Linear(72,12))
        def forward(self,idx,pos,v,length):
            x=nn.utils.rnn.pack_padded_sequence(self.emb(idx),length,batch_first=True,enforce_sorted=False)
            h=nn.utils.rnn.pad_packed_sequence(self.enc(x)[0],batch_first=True)[0]
            h=h[torch.arange(len(idx))[:,None],pos]
            roles=h[:,order].flatten(2)
            scene=h.mean(1)[:,None,:].expand(-1,6,-1)
            out=self.head(torch.cat((roles,scene,v[:,order]),-1)).flatten(1)
            return out.masked_fill(illegal[None,:],-1e4)
    m=Model();initial=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(300):
        rows=rng.sample(data["train"],24)
        idx,pos,v,length,label=batch(rows);opt.zero_grad()
        nn.functional.cross_entropy(m(idx,pos,v,length),label).backward();opt.step()
    m.eval()
    ex=load_executor(DIGIT,expected_sha256=DIGIT_SHA);stats={}
    with torch.inference_mode():
        for split,rows in data.items():
            result=defaultdict(Counter)
            for i in range(0,len(rows),32):
                block=rows[i:i+32];idx,pos,v,length,label=batch(block)
                est=m(idx,pos,v,length).argmax(1).tolist()
                for guess,(_,_,_,target,(_,_,vals,gold,trace,family)) in zip(est,block,strict=True):
                    path=decode_path(guess)
                    y,_,_=execute_neural(path,vals,ex)
                    oracle,_,_=execute_neural(gold,vals,ex)
                    score=dict(rows=1,exact_ordered_plan=guess==target,exact_tree=tree(path)==tree(gold),
                               first_action=path[0]==gold[0],operators=tuple(x[0] for x in path)==tuple(x[0] for x in gold),
                               exact_neural_answer=y==trace[-1],oracle_digitnet=oracle==trace[-1])
                    for k in ("all",family):result[k].update(score)
            stats[split]=result
    checkpoint=a.out.with_suffix(".pt");temp=checkpoint.with_suffix(".partial")
    torch.save(dict(model=m.state_dict(),vocabulary=vocab,arm=a.arm,seed=a.seed),temp);temp.replace(checkpoint)
    return dict(metrics=stats,init_sha=initial,weight_sha=sha256(checkpoint.read_bytes()).hexdigest(),
                rate_sha=rates_sha,digit_sha=DIGIT_SHA,seed=a.seed,arm=a.arm,updates=300,
                parameters=sum(x.numel() for x in m.parameters()),rate_counts=cue)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","root","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--arm",choices=("predicted","rotated","zero"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    a=p.parse_args()
    seal,ds=scope(a,include_rows=True)
    assert seal==read(a.root/"v212-dmath-closed-plans.json") and seal["admitted"]
    atomic(a.out,dict(source={k:v["seal"] for k,v in seal["splits"].items()},**train(a,ds)))
