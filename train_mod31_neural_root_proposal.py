"""Learn to propose one root of a typed equation, not certify its root set."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn

from audit_affine_neural_equation import ref
from learned_arithmetic_chain import save
from vm_math_affine_neural_demo import model_for
from vm_math_affine_neural_equation import equation_program
from vm_math_affine_neural_expression import execute_trees,parser_for


STEPS=600
TOK=re.compile(r"[0-9]+|[x=()+*/-]")
TRAIN=("{0}*x+{1}={2}","({0}+x)*{1}={2}","x*x+{0}*x={1}+{2}","(x-{0})*(x+{1})={2}",
       "x/({0}+1)={1}+{2}","(x+{0})/(x+{1})={2}")
SHIFT=("{0}+({1}-x)*{2}={3}","({0}*x+{1})/({2}+1)={3}",
       "x*(x+{0})={1}+{2}*x","(x*x+x*{0})/(x+{1})={2}")
ALPH={k:i+1 for i,k in enumerate([str(x) for x in range(31)]+list("x=()+*/-"))}


def cases(seed,n,frames,exclude,root_required=False):
    r=random.Random(seed);data=[];seen=set();tries=0
    while len(data)<n:
        tries+=1
        if tries>50*n:raise ValueError("template capacity cannot fill distinct cohort")
        form=frames[len(data)%len(frames)]
        s=form.format(*(r.randrange(31) for _ in range(4)))
        if s in exclude or s in seen:continue
        y=ref(s)
        if root_required and not y["roots"]:continue
        data.append((s,y["roots"]));seen.add(s)
    return data


def encoding(batch):
    seq=[[ALPH[x] for x in TOK.findall(q)] for q,_ in batch]
    rows=torch.zeros((len(seq),max(map(len,seq))),dtype=torch.long)
    for i,z in enumerate(seq):rows[i,:len(z)]=torch.tensor(z)
    mask=torch.zeros((len(seq),31),dtype=torch.bool)
    for i,(_,a) in enumerate(batch):
        if a:mask[i,a]=True
    return rows,mask


class Proposal(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(ALPH)+1,40,padding_idx=0)
        self.r=nn.GRU(40,56,bidirectional=True,batch_first=True)
        self.out=nn.Sequential(nn.LayerNorm(112),nn.Linear(112,31))

    def forward(self,x):
        z=self.e(x)
        n=x.ne(0).sum(1)
        p=nn.utils.rnn.pack_padded_sequence(z,n.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.r(p)
        return self.out(torch.cat((h[0],h[1]),-1))


@torch.inference_mode()
def audit(model,source,seed):
    logits=[]
    for i in range(0,len(source),128):
        z,_=encoding(source[i:i+128]);logits+=model(z).topk(4).indices.tolist()
    net,_=model_for(seed);syntax=parser_for(7)
    count=Counter()
    for cond,picks in (("learned",logits),("fixed",[[0,7,15,23]]*len(source))):
        programs=[]
        for (s,_),four in zip(source,picks,strict=True):
            arms=equation_program(s,syntax)
            for x in four:
                for p in arms:programs.append([("number",str(x)) if z==("number","31") else z for z in p])
        values,_=execute_trees(net,programs,share=True)
        for i,((_,gold),cand) in enumerate(zip(source,picks,strict=True)):
            v=values[8*i:8*i+8]
            good=[x for x,l,r in zip(cand,v[::2],v[1::2],strict=True) if l["value"] is not None and l["value"]==r["value"]]
            count[cond+"_verified_one"]+=bool(good)
            count[cond+"_first_verified"]+=bool(good and good[0]==cand[0])
            count[cond+"_false_verification"]+=any(x not in gold for x in good)
            count[cond+"_outside_candidates"]+=not gold
    return dict(counts=count,n=len(source),solvable=sum(bool(x) for _,x in source),
                source_sha256=sha256(json.dumps(source,separators=(",",":")).encode()).hexdigest())


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    wall,cpu=perf_counter(),process_time()
    train=cases(77219,4800,TRAIN,set(),True)
    names={s for s,_ in train}
    hold=cases(916600,400,TRAIN,names)
    names.update(s for s,_ in hold)
    shifted=cases(310082,400,SHIFT,names)
    model=Proposal();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    cfg=dict(version=1,seed=a.seed,steps=STEPS,train_rows=len(train),base_scope="typed mod31, no text-story input",
             train_sha256=sha256(json.dumps(train,separators=(",",":")).encode()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 1<=z["step"]<=STEPS:raise ValueError("changed root-task scope")
        opt.load_state_dict(z["optimizer"]);model.load_state_dict(z["model"]);previous,history=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        previous,history=0,[]
    for step in range(previous+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([7619,a.seed,step]))
        x,y=encoding([train[i] for i in rng.integers(0,len(train),64)])
        logits=model(x)
        loss=(logits.logsumexp(1)-logits.masked_fill(~y,-1e4).logsumexp(1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%100==0:
            history.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    model.eval()
    output={k:audit(model,v,a.seed) for k,v in (("seen_grammar",hold),("new_grammar",shifted))}
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:t.detach().numpy() for k,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    z=dict(config=cfg,history=history,results=output,steps=STEPS,weights_sha256=sha256(w.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    q=a.out/"result.tmp";q.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");q.replace(a.out/"result.json")
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
