"""Paired from-scratch language warmup, then an identical checked planner fit."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
import torch.nn.functional as F

from learned_arithmetic_chain import save
from learned_gsm_baseline import Q,UNK,read,tokens
from learned_operation_triplets import OperationTriplets
from learned_plan_reordering import row_loss
from learned_trace_planner import MENTIONS,WORDS
from neural_language_masks import pair,WORD
from neural_trace_corpus import WORD_VALUES, mentions
from train_constant_planner import batch,prepare


CORPUS="ed17b946feeb200ec3fe06b577367c428700521b8f6b0a6ae60bd807a5ce482c"
SPECIAL=["<pad>","<unk>","<question>","<masked>"]
SOURCE_TYPES=("gsm_fit","mathqa_train_questions")


def question(q):
    return (["<question>",*tokens(q)], [1+len(tokens(q[:span[0]]))
            for span,_ in mentions(q,words=True)])


def corpus(path):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=CORPUS:
        raise ValueError("question-only manifest mismatch")
    d=json.loads(raw)
    if set(d)!=set(SOURCE_TYPES) or len(d["gsm_fit"])!=4192 or len(d["mathqa_train_questions"])!=5048:
        raise ValueError("unexpected question corpus")
    tally=Counter()
    for dataset in SOURCE_TYPES:
        for item in d[dataset]:
            if not {"question","source_id"}<=set(item)<={"question","source_id","category"}:
                raise ValueError("derived labels are not allowed in language warmup")
            tally.update(tokens(item["question"]))
    vocab=SPECIAL+[x for x in sorted(tally,key=lambda k:(-tally[k],k))[:3072] if x not in SPECIAL]
    dic={x:i for i,x in enumerate(vocab)}
    prepared=[]
    count=Counter()
    for source in SOURCE_TYPES:
        items=[]
        for record in d[source]:
            words,pos=question(record["question"])
            if not 2<=len(pos)<=MENTIONS or not words or len(words)>WORDS or max(pos)>=len(words):
                continue
            known=[w if w in dic else "<unk>" for w in words]
            if sum(bool(WORD.fullmatch(v)) and v not in WORD_VALUES for v in known)<5:
                continue
            items.append((record["source_id"],known,pos))
        prepared.append(items)
        count[source]=len(items)
    if min(count.values())<3000:
        raise ValueError("insufficient lexical coverage")
    return d["gsm_fit"],prepared,vocab,dic,count


def fit_data(gsm,seal,dic):
    _,constants,structure,ids=prepare(gsm,include_source_ids=True)
    sel=ids["enhanced"]["train"]
    if set(ids["enhanced"]["held"])&set(sel) or [x["source_id"] for x in seal]!=sel:
        raise ValueError("supervised fit split differs")
    raw=read(gsm,"train")
    out=[]
    for r,(_,old_positions,steps) in zip(seal,structure["enhanced"]["train"],strict=True):
        q=r["question"]
        if q!=raw[r["source_id"]]["question"]:
            raise ValueError("question identity mismatch")
        w,p=question(q)
        if p!=old_positions or not w or w[0]!="<question>":
            raise ValueError("numeric pointer slots changed")
        out.append(([dic.get(x,UNK) for x in w],p,steps))
    return out,constants


def language_batch(pool,dic,seed,step,arm):
    g=np.random.default_rng(np.random.SeedSequence([109481,seed,step]))
    cases=[];active=[];xy=[];gold=[]
    for domain,x in enumerate(pool):
        for idx in g.integers(0,len(x),16):
            source_id,words,numpos=x[idx]
            real,perm,ref=pair(words,seed,step,source_id+100000*domain)
            selected=real if arm=="ordered" else perm
            k=len(cases)
            cases.append(([dic[w] for w in selected],numpos,[]))
            for i,label in ref:
                active.append(k);xy.append(i);gold.append(dic[label])
    x,p,v,*_=batch(cases,np.arange(len(cases)))
    return x,p,v,torch.tensor(active),torch.tensor(xy),torch.tensor(gold)


def masked_logits(net,tok,pos,valid,row,target):
    states,_,_=net.encode(tok,pos,valid)
    # Score only the selected states. No batch × length × vocabulary logits or extra head.
    return F.linear(states[row,target],net.emb.weight)/(net.emb.embedding_dim**.5)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    init=perf_counter()
    fit_ids,lang,vocab,dic,coverage=corpus(a.corpus)
    fit,constants=fit_data(a.gsm,fit_ids,dic)
    torch.manual_seed(a.seed)
    net=OperationTriplets(len(vocab),True,True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015)
    warm_end=a.warm_steps
    total=warm_end+a.fit_steps
    cfg=dict(seed=a.seed,language_denoising=a.arm,arm="enhanced",triplets="reconciled",triplet_width=96,
             pinned_language_corpus=CORPUS,constants=[str(x) for x in constants],language_coverage=coverage,
             warm_steps=warm_end,fit_steps=a.fit_steps,warm_lr=.001,fit_lr=.0008,weights_from_scratch=True,
             params=sum(x.numel() for x in net.parameters()),batch_size=32)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    if a.resume:
        z=torch.load(ck,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=total: raise ValueError("different resumed experiment")
        net.load_state_dict(z["model"]);optimizer.load_state_dict(z["optimizer"])
        old,hist=z["step"],z["history"]
    else:
        if ck.exists(): raise FileExistsError(ck)
        old,hist=0,[]
    wall,cpu=perf_counter(),process_time()
    pause=getattr(a,"pause_after",None)
    if pause is not None and not old<pause<total:
        raise ValueError("pause boundary must follow last checkpoint and precede completion")
    through=pause if pause is not None else total
    for step in range(old+1,through+1):
        warm=step<=warm_end
        for group in optimizer.param_groups: group["lr"]=cfg["warm_lr" if warm else "fit_lr"]
        if warm:
            x,p,m,i,j,y=language_batch(lang,dic,a.seed,step,a.arm)
            score=masked_logits(net,x,p,m,i,j)
            value=F.cross_entropy(score,y)
            diag=dict(masked_tokens=int(y.numel()),matched=int((score.argmax(-1)==y).sum()))
        else:
            g=np.random.default_rng(np.random.SeedSequence((109569,a.seed,step-warm_end)))
            ids=g.integers(0,len(fit),32)
            x,p,m,z,l,r=batch(fit,ids)
            o,_,_,h=net(x,p,m,z.shape[1],with_cube=True)
            value=row_loss(o,h,(z,l,r)).mean()
            diag={}
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step%100==0 or step in (total,warm_end,pause):
            report=dict(step=step,phase="language" if warm else "planner",loss=float(value.detach()),**diag)
            hist.append(report)
            save(ck,dict(step=step,model=net.state_dict(),optimizer=optimizer.state_dict(),contract=cfg,history=hist))
            print(json.dumps(report),flush=True)
    if pause is not None:
        return dict(status="paused",step=pause,history=hist,start=old,config=cfg,
                    wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(vocab),
                            **{n:t.detach().numpy() for n,t in net.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    done=dict(config=cfg,steps=total,starting_step=old,weights_sha256=sha256(w.read_bytes()).hexdigest(),
              history=hist,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
              elapsed_total_seconds=perf_counter()-init,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(done,sort_keys=True,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    return done


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","corpus","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("ordered","scrambled","no-warmup"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--warm-steps",type=int,default=300)
    p.add_argument("--fit-steps",type=int,default=500)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--pause-after",type=int)
    a=p.parse_args()
    if not 1<=a.fit_steps<=700 or (
            a.arm=="no-warmup" and a.warm_steps!=0 or a.arm!="no-warmup" and not 1<=a.warm_steps<=500):
        p.error("bounded matched planner pilot only; no-warmup requires zero warm steps")
    print(json.dumps(run(a),indent=2,allow_nan=False))
