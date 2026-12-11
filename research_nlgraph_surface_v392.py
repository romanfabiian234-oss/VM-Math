"""Scratch sequence routing on authored command contrasts over disjoint NLGraph roots."""
import argparse
import json
from pathlib import Path
import random
import re
from collections import Counter,defaultdict
import torch
from torch import nn
from research_nlgraph_goal_v390 import parse,read,identity,duplicate,floyd,nx

TRAIN=(
    "Ignore {decoy} and follow {target}.",
    "Follow {target} and not {decoy}.",
    "Do not use {decoy}; use {target}.",
    "Use {target}; do not use {decoy}.",
)
HELD=(
    "Do not follow {decoy}; instead follow {target}.",
    "Use {target} instead of {decoy}.",
    "Ignore {decoy}; it is {target} you should use.",
    "It is {target} you should follow; never use {decoy}.",
)
TOKENS=re.compile(r"[a-z]+")
SLOTS=("alpha","beta")

def panels(train,test):
    train_roots=defaultdict(list); seen=defaultdict(list); result={}
    for split,rows in (("train",train),("dev",test)):
        outputs=[]
        for i,row in rows.items():
            g,s,t=parse(row)
            key=identity(g)
            if duplicate(g,train_roots[key] if split=="dev" else seen[key]):continue
            seen[key].append(g)
            if split=="train":train_roots[key].append(g)
            distances=floyd(g,lambda w:w)
            ds=distances[s][t]
            valid=[v for v in g if v not in (s,t) and distances[s][v] not in (ds,float("inf"))]
            if not valid:continue
            v=random.Random("nlgraph-v392:"+i).choice(valid)
            if ds!=nx.dijkstra_path_length(g,s,t) or distances[s][v]!=nx.dijkstra_path_length(g,s,v):
                raise ValueError("solver disagreement")
            opts=[int(ds),int(distances[s][v])]
            if random.Random("nlgraph-v392-binding:"+i).randrange(2):opts.reverse()
            outputs.append(tuple(opts))
        result[split]=outputs
    return result

def examples(graphs,forms):
    rows=[]
    for graph_id,opts in enumerate(graphs):
        for fi,form in enumerate(forms):
            for label in range(2):
                sentence=form.format(target=SLOTS[label],decoy=SLOTS[1-label]).lower()
                toks=TOKENS.findall(sentence)
                assert all(toks.count(s)==1 for s in SLOTS)
                rows.append((graph_id,fi,toks,label,opts))
    return rows

class Router(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n,20,padding_idx=0)
        self.core=nn.GRU(20,32,batch_first=True)
        self.readout=nn.Linear(32,2)
    def forward(self,x,ends):
        y,_=self.core(self.emb(x))
        return self.readout(y[torch.arange(len(x)),ends])

def evaluate(train_data,dev_data,seed):
    torch.manual_seed(seed);random.seed(seed)
    voc={k:i+2 for i,k in enumerate(sorted({t for r in train_data for t in r[2]}))}
    def tensors(rows):
        seq=[[voc.get(t,1) for t in r[2]] for r in rows]
        n=max(map(len,seq))
        return (torch.tensor([r+[0]*(n-len(r)) for r in seq]),
                torch.tensor([len(r)-1 for r in seq]),torch.tensor([r[3] for r in rows]))
    # Repeat graph-independent command forms in metrics, but fit each distinct command only once.
    unique={tuple(r[2]):r for r in train_data}
    tx,te,ty=tensors(list(unique.values()))
    model=Router(len(voc)+2)
    opt=torch.optim.AdamW(model.parameters(),lr=.015)
    for _ in range(100):
        opt.zero_grad()
        loss=nn.functional.cross_entropy(model(tx,te),ty)
        loss.backward(); opt.step()
    out={}
    for name,rows in (("matched",train_data),("held_surface",dev_data)):
        with torch.inference_mode():
            dx,de,dy=tensors(rows)
            pred=model(dx,de).argmax(1).tolist()
        per={}; pairs=defaultdict(list)
        for pred_i,(root,form,toks,label,opts) in zip(pred,rows):
            keys=per.setdefault(form,Counter())
            order=[SLOTS.index(w) for w in toks if w in SLOTS]
            evals={"gru":pred_i,"first":order[0],"last":order[-1],"bag_constant":0}
            keys["questions"]+=1
            for k,p in evals.items():
                yes=(p==label and opts[p]==opts[label])
                keys[k]+=yes
                pairs[(root,form,k)].append(yes)
        for (_,form,k),vals in pairs.items():
            per[form][k+"_pairs"]+=int(len(vals)==2 and all(vals))
        out[name]=per
    return out

def main():
    p=argparse.ArgumentParser()
    for opt in ("train","test","out"):p.add_argument("--"+opt,required=True)
    p.add_argument("--threads",type=int,choices=[1],default=1)
    p.add_argument("--receipt"); a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.receipt:
        x=json.loads(Path(a.receipt).read_text())
        if x["route"]!="diagnose_transfer":raise ValueError("wrong route")
        eligible=[]
        for run in x["runs"]:
            rows=list(run["held_surface"].values())
            eligible.append({"paired":sum(r["gru_pairs"] for r in rows),
                "total":sum(r["questions"]//2 for r in rows),
                "all_families_pass":all(r["gru_pairs"]==r["questions"]//2 for r in rows)})
        x={"route":"no_adoption", "held_summary":eligible,
           "reason":"Authored shift only; shared command wording and a two-option selector are not general endpoint grounding."}
    else:
        data=panels(read("train",a.train),read("test",a.test))
        nums={s:len(g) for s,g in data.items()}
        if nums["train"]<32 or nums["dev"]<16:
            x={"route":"shortfall","roots":nums,"runs":[]}
        else:
            tm,held=examples(data["train"],TRAIN),examples(data["dev"],HELD)
            x={"route":"diagnose_transfer","roots":nums,"unique_training_commands":len({tuple(x[2]) for x in tm}),
               "runs":[evaluate(tm,held,s) for s in (37,83)]}
    with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()
