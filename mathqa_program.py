"""Scratch-trained MathQA program decoder; questions only at prediction time."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
import torch
from torch import nn

from mathqa_verified import ARITIES, PROBLEM_NUM, Rejected, compile_program, ingest, numbers, structural_groups, verify

STEPS, POINTERS, WIDTH = 14, 16, 768
TOKENS = re.compile(r"[a-z]+|@\d+|[%$:/+*-]")
PADDING, START, END = "<pad>", "<start>", "<end>"
OPS = tuple(sorted(ARITIES))
BASE = (PADDING, START, END, *OPS, *(f"n{i}" for i in range(POINTERS)),
        *(f"#{i}" for i in range(STEPS-1)))


def pools(path):
    rows = []
    for split, original in ingest(path):
        if split not in ("train.json", "test.json"):
            continue
        for row in original:
            try:
                rows.append((split, verify(row)))
            except (ArithmeticError, ValueError):
                pass
    return {k: [a for _, a in v] for k, v in structural_groups(rows)[0].items()}


def words(question):
    i = 0
    def replace(_):
        nonlocal i
        token = f" @{i} "
        i += 1
        return token
    return TOKENS.findall(PROBLEM_NUM.sub(replace,question.lower()))


def features(rows):
    result = np.zeros((len(rows), WIDTH), np.float32)
    for i, row in enumerate(rows):
        pieces = words(row.question)
        for word in pieces + [f"{a}:{b}" for a,b in zip(pieces,pieces[1:])]:
            h = int.from_bytes(hashlib.blake2b(word.encode(),digest_size=4).digest(),"little")
            result[i,h % WIDTH] += 1
    return np.log1p(result)


def flatten(code):
    return [s for op,args in code for s in [op,*("const_"+v if tag=="C" else f"{tag}{v}" for tag,v in args)]]


def program(tokens):
    result = []
    pos = 0
    while pos < len(tokens):
        op = tokens[pos]
        arity = ARITIES[op]
        args = tokens[pos+1:pos+arity+1]
        if len(args) != arity:
            raise Rejected("truncated")
        result.append(f"{op}({','.join(args)})")
        pos += arity+1
    return "|".join(result)


def allowed(vocab, n, step, left):
    if left:
        return [i for i,w in enumerate(vocab)
                if w.startswith("const_") or (w[0]=="n" and w[1:].isdigit() and int(w[1:])<n)
                or (w[0]=="#" and int(w[1:])<step)]
    if step == STEPS:
        return [2]
    # A valid first operation needs at least one number or learned constant.
    return ([i for i,w in enumerate(vocab) if w in ARITIES]
            + ([2] if step else []))


def labels(rows):
    return [flatten(compile_program(a.formula,numbers(a.question))[1]) for a in rows]


class Decoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.encode = nn.Linear(WIDTH, 24)
        self.embed = nn.Embedding(size,12)
        self.gru = nn.GRU(36,24,batch_first=True)
        self.emit = nn.Linear(24,size)

    def forward(self, x, y, state=None):
        context = torch.tanh(self.encode(x))
        z = torch.cat((self.embed(y),context[:,None,:].expand(-1,y.shape[1],-1)),dim=-1)
        h,state = self.gru(z,context.unsqueeze(0) if state is None else state)
        return self.emit(h),state


@torch.no_grad()
def predict(model, x, rows, vocab):
    out=[]
    for first in range(0,len(rows),128):
        xx=x[first:first+128]
        n=[len(numbers(a.question)) for a in rows[first:first+128]]
        y=torch.full((len(n),1),1,dtype=torch.long)
        seq=[[] for _ in n]
        left=[0]*len(n)
        step=[0]*len(n)
        done=[False]*len(n)
        h=None
        for _ in range(3*STEPS+1):
            logits,h=model(xx,y,h)
            for i,k in enumerate(n):
                if done[i]:
                    y[i,0]=0
                    continue
                options=allowed(vocab,k,step[i],left[i])
                if not options:
                    done[i]=True
                    continue
                t=options[int(logits[i,0,options].argmax())]
                y[i,0]=t
                w=vocab[t]
                if w==END:
                    done[i]=True
                    continue
                seq[i].append(w)
                if left[i]:
                    left[i]-=1
                    if left[i]==0:
                        step[i]+=1
                else:
                    left[i]=ARITIES[w]
            if all(done):
                break
        out.extend(program(s) if d and not l else None for s,d,l in zip(seq,done,left))
    return out


def score(rows, forms):
    out=Counter(total=len(rows))
    for row,p in zip(rows,forms,strict=True):
        if p is None:
            out["abstained"]+=1
            continue
        try:
            got,code=compile_program(p,numbers(row.question))
        except (ValueError,ArithmeticError):
            out["abstained"]+=1
            continue
        gold_code=compile_program(row.formula,numbers(row.question))[1]
        out["right" if got==row.gold else "wrong"]+=1
        out["program_exact"]+=int(code==gold_code)
        out["operation_sequence_exact"]+=int([op for op,_ in code]==[op for op,_ in gold_code])
    return dict(sorted(out.items()))


def retrieval(x, rows, train_x, train, idf):
    def tfidf(a):
        a=a*idf
        return a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    m=tfidf(train_x)
    out=[]
    for first in range(0,len(rows),128):
        sim=tfidf(x[first:first+128]) @ m.T
        # Full stable order fixes tie breaking and permits same-number-count preference.
        for row, ss in zip(rows[first:first+128],sim,strict=True):
            ns=numbers(row.question)
            ranked=np.argsort(-ss,kind="stable")[:32]
            candidates=list(ranked)
            counts=[len(numbers(train[i].question)) for i in candidates]
            candidates=[i for i,k in zip(candidates,counts) if k==len(ns)]+candidates
            found=None
            for i in candidates:
                p=train[i].formula
                try:
                    compile_program(p,ns)
                except (ArithmeticError,ValueError):
                    continue
                found=p
                break
            out.append(found)
    return out


def run(archive, seed, epochs, weights):
    start=time.process_time()
    torch.set_num_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    sets=pools(archive)
    data={k:features(r) for k,r in sets.items()}
    base=data["train"]
    idf=np.log((1+len(base))/(1+(base>0).sum(0)))+1
    tensors={k:torch.from_numpy((a/3).astype(np.float32)) for k,a in data.items()}
    train=sets["train"]
    target=labels(train)
    counts=Counter(w for y in target for w in y if w.startswith("const_"))
    vocab=BASE+tuple(w for w,_ in sorted(counts.items(),key=lambda t:(-t[1],t[0]))[:18])
    token_id={w:i for i,w in enumerate(vocab)}
    idx=[i for i,seq in enumerate(target) if all(w in token_id for w in seq)]
    maxlen=1+max(len(target[i]) for i in idx)
    y=torch.zeros((len(idx),maxlen+1),dtype=torch.long)
    for j,i in enumerate(idx):
        seq=[1,*map(token_id.__getitem__,target[i]),2]
        y[j,:len(seq)]=torch.tensor(seq)
    x=tensors["train"][idx]
    model=Decoder(len(vocab))
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.006)
    best_key=(-1,-len(sets["dev"])-1)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        sum_loss=0.
        for block in torch.randperm(len(x)).split(96):
            logits,_=model(x[block],y[block,:-1])
            loss=nn.functional.cross_entropy(logits.flatten(0,1),y[block,1:].flatten(),ignore_index=0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
            sum_loss+=float(loss.detach())*len(block)
        model.eval()
        dv=score(sets["dev"],predict(model,tensors["dev"],sets["dev"],vocab))
        key=dv.get("right",0),-dv.get("wrong",0)
        history.append({"epoch":epoch,"loss":sum_loss/len(x),"dev":dv})
        if key>best_key:
            best_key=key
            saved={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
            best_epoch=epoch
    weights.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(weights,**saved,vocab=np.array(vocab),seed=np.array(seed),epoch=np.array(best_epoch))
    # Evaluate from the written checkpoint, not the final training epoch.
    with np.load(weights,allow_pickle=False) as c:
        model.load_state_dict({k:torch.from_numpy(c[k]) for k in saved})
    output={}
    for split,rows in sets.items():
        if split=="train":
            continue
        output[split]={}
        for key,fn in (("tfidf_transfer",lambda:retrieval(data[split],rows,base,train,idf)),
                       ("scratch_constrained",lambda:predict(model,tensors[split],rows,vocab))):
            started=time.perf_counter()
            output[split][key]=score(rows,fn())
            output[split][key]["wall_s"]=time.perf_counter()-started
    return {"seed":seed,"epochs":epochs,"selected_epoch":best_epoch,"train_total":len(train),
            "train_used":len(idx),"vocab_size":len(vocab),"parameters":sum(p.numel() for p in model.parameters()),
            "checkpoint_bytes":weights.stat().st_size,"history":history,"metrics":output,
            "cpu_s":time.process_time()-start,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--epochs",type=int,choices=range(1,25),default=8)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(run(args.archive,args.seed,args.epochs,args.weights),indent=2)+"\n")
