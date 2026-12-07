"""Train a small program reranker only on verified MathQA train rows."""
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

from mathqa_program import features, words
from mathqa_verified import ARITIES,compile_program,ingest,numbers,structural_groups,verify

DIM=256


def pools(path):
    rows=[]
    challenge=[]
    for f,rs in ingest(path):
        if f not in ("train.json","challenge_test.json"):continue
        for r in rs:
            try:a=verify(r)
            except (ValueError,ArithmeticError):continue
            if f=="train.json":
                rows.append((f,a))
            else:challenge.append(a)
    return [a for _,a in structural_groups(rows)[0]["train"]],challenge


def feat(q,code):
    out=np.zeros(DIM,np.float32)
    tokens=sorted(set(w for w in words(q) if w.isalpha()))[:32]
    sig=[op for op,args in code]
    used={(tag,i) for _,args in code for tag,i in args if tag=="n"}
    # Compact lexical × operation evidence, plus program size and unique source pointers.
    marks=["step:"+str(len(sig)),"used:"+str(len(used)), "first:"+sig[0],"last:"+sig[-1]]
    marks+= [a+":"+w for a in set(sig) for w in tokens]
    for k in marks:
        j=int.from_bytes(hashlib.blake2b(k.encode(),digest_size=4).digest(),"little")%DIM
        out[j]=1
    return out


def valid(f,ns):
    try:return compile_program(f,ns)
    except (ValueError,ArithmeticError):return None


def train(rows,seed=817):
    rng=random.Random(seed)
    bank=[]
    ys=[]
    eligible=list(range(len(rows)))
    rng.shuffle(eligible)
    seen=0
    for idx in eligible[:2300]:
        a=rows[idx]
        ns=numbers(a.question)
        g,code=compile_program(a.formula,ns)
        negatives=[]
        # Use bounded op substitutions and programs from other training rows, not test outcomes.
        forms=[rows[rng.randrange(len(rows))].formula for _ in range(9)]
        steps=a.formula.strip().rstrip("|").split("|")
        j=rng.randrange(len(steps))
        op=code[j][0]
        choices=sorted(k for k in ARITIES if k!=op and ARITIES[k]==ARITIES[op])
        if choices:
            bad=steps.copy()
            bad[j]=re.sub("^[a-z_]+",rng.choice(choices),steps[j])
            forms.insert(0,"|".join(bad))
        for f in forms:
            p=valid(f,ns)
            if p is not None and p[0]!=g:
                negatives.append(p[1])
                if len(negatives)==2:break
        if not negatives:continue
        seen+=1
        pos=feat(a.question,code)
        for neg in negatives:
            v=pos-feat(a.question,neg)
            if np.any(v):bank.extend([v,-v]);ys.extend([1.,0.])
    X=np.asarray(bank,np.float32)
    y=np.asarray(ys,np.float32)
    w=np.random.default_rng(seed).normal(0,.02,DIM).astype(np.float32)
    t=time.perf_counter()
    for _ in range(100):
        p=1/(1+np.exp(-np.clip(X@w,-25,25)))
        w-=.55*((X.T@(p-y))/len(y)+.007*w)
    return w,{"question_rows":seen,"pair_rows":len(y),"train_wall_s":time.perf_counter()-t}


def run(path,out,ck):
    t=time.process_time()
    tr,de=pools(path)
    w,summary=train(tr)
    np.savez_compressed(ck,w=w)
    with np.load(ck,allow_pickle=False) as f:w=f["w"]
    x,y=features(tr),features(de)
    idf=np.log((1+len(x))/(1+(x>0).sum(0)))+1
    def unit(z):
        z=z*idf
        return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    sim=unit(y)@unit(x).T
    known_fam={a.family for a in tr};known_text={a.normalized for a in tr}
    m={"all":Counter(),"novel":Counter()}
    for a,r in zip(de,sim,strict=True):
        counters=[m["all"]]
        if a.family not in known_fam and a.normalized not in known_text:counters.append(m["novel"])
        ns=numbers(a.question)
        order=np.argsort(-r,kind="stable")[:12]
        cand=[]
        for i in order:
            s=valid(tr[i].formula,ns)
            if s is not None:cand.append(s)
        for c in counters:
            c["total"]+=1
            if not cand:c["abstained"]+=1
        if not cand:continue
        best=max(range(len(cand)),key=lambda i:float(feat(a.question,cand[i][1])@w))
        for c in counters:
            c["retrieval_right"]+=int(cand[0][0]==a.gold)
            c["rerank_right"]+=int(cand[best][0]==a.gold)
            c["oracle_has_right"]+=int(any(q==a.gold for q,_ in cand))
            c["rescued"]+=int(cand[0][0]!=a.gold and cand[best][0]==a.gold)
            c["regressed"]+=int(cand[0][0]==a.gold and cand[best][0]!=a.gold)
    out.write_text(json.dumps({"train":summary,"challenge":m,"cpu_s":time.process_time()-t,
      "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.archive,a.out,a.weights)
