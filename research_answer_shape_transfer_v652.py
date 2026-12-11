"""Frozen three-arm text-only answer-shape classifiers, source-group held out."""
import argparse
import collections
import math
import re
from pathlib import Path

import torch

from experiment_queue import atomic
from research_formal_answer_shape_v651 import load,normalize,parse,shape,SOURCES

ROLES=["scalar","set","function","proposition","compound"]
STOP=re.compile(r"\b(?:find|determine|compute|evaluate|give|prove|show|decide|list|what is|what are|how many|is it|for which)\b",re.I)


def tidy(s):
    return re.sub(r"\b\d+\b","#"," ".join(re.findall(r"\w+|[∈∀∃≤≥=<>]",s.lower())))


def sig(s):
    w=normalize(s).split()
    return set(zip(w,w[1:],w[2:]))


def purge(train,test):
    """Text-only lexical decontamination, not proof of semantic independence."""
    index=collections.defaultdict(list)
    ts=[sig(r["problem"]) for r in test]
    for i,v in enumerate(ts):
        for j in v:index[j].append(i)
    keep=[]
    for x in train:
        t=sig(x["problem"])
        counts=collections.Counter(i for f in t for i in index.get(f,[]))
        if any(n/(len(t)+len(ts[i])-n)>=0.56 for i,n in counts.items()):
            continue
        keep.append(x)
    return keep


def feats(s,arm):
    g=tidy(s).split()
    candidates=list(STOP.finditer(s))
    req=tidy(s[candidates[-1].start():]).split()[:38] if candidates else g[-26:]
    def grams(seq,prefix):
        return {prefix+v for v in seq}|{prefix+a+"@"+b for a,b in zip(seq,seq[1:])}
    if arm=="all":
        return grams(g,"t:")
    if arm=="directive":
        return grams(req,"t:")
    return grams(g,"g:")|grams(req,"r:")


def run(train,test,arm,seed):
    torch.manual_seed(seed)
    fs=[feats(row["problem"],arm) for row in train]
    count=collections.Counter(v for words in fs for v in words)
    vocab={f:i for i,f in enumerate(sorted((f for f,n in count.items() if n>=2),key=lambda f:(-count[f],f))[:6500])}
    def matrix(seq):
        X=torch.zeros((len(seq),len(vocab)))
        for i,q in enumerate(seq):
            nums=[vocab[k] for k in q if k in vocab]
            if nums:
                X[i,nums]=1/math.sqrt(len(nums))
        return X
    X=matrix(fs)
    observed=sorted({shape(r["atype"]) for r in train})
    y=torch.tensor([observed.index(shape(r["atype"])) for r in train],dtype=torch.long)
    counts=torch.bincount(y,minlength=len(observed)).to(torch.float32)
    weights=(len(y)/(len(observed)*counts)).sqrt()
    model=torch.nn.Linear(len(vocab),len(observed))
    opt=torch.optim.AdamW(model.parameters(),lr=0.045,weight_decay=0.015)
    for _ in range(160):
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(model(X),y,weight=weights)
        loss.backward()
        opt.step()
    Xv=matrix([feats(r["problem"],arm) for r in test])
    with torch.no_grad():
        prob,idx=model(Xv).softmax(dim=-1).max(dim=-1)
    return [(observed[int(c)],float(p)) for p,c in zip(prob,idx)],observed


def summarize(pred,test):
    hits=collections.Counter()
    ns=collections.Counter()
    sel={}
    for (r,p),x in zip(pred,test):
        gold=shape(x["atype"])
        ns[gold]+=1
        hits[gold]+=r==gold
    for t in (0.75,0.90):
        ids=[i for i,(r,p) in enumerate(pred) if p>=t]
        sel[str(t)]=[sum(pred[i][0]==shape(test[i]["atype"]) for i in ids),len(ids)]
    return dict(total=len(test),right=sum(hits.values()),roles={c:[hits[c],n] for c,n in sorted(ns.items())},
                at_confidence_right_and_covered=sel)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    rows,_=parse(load(args.inputs))
    result={}
    for source in SOURCES:
        test=[r for r in rows if r["source"]==source]
        alltrain=[r for r in rows if r["source"]!=source and shape(r["atype"]) in ROLES]
        train=purge(alltrain,test)
        series={"always_scalar":summarize([("scalar",1)]*len(test),test)}
        for arm in ("all","directive","dual"):
            for seed in (974,1016):
                pred,train_roles=run(train,test,arm,seed)
                series[arm+str(seed)]=summarize(pred,test)
        result[source]=dict(train=len(train),removed_near=int(len(alltrain)-len(train)),
                            observed_train_roles=train_roles,arms=series)
    atomic(args.out,dict(route="actual_fit_source_transfer_declared_output_shape_not_math",
                         epochs=160,source_holds=result,purity="normalized duplicates excluded all; cross-source near text removed, semantic overlap unknown"))
if __name__=="__main__":
    main()
