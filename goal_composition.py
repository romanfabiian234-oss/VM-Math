"""Question composition test: resolve owner pointer and time separately."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np

WIDTH = 384
RECORD = re.compile(r"([A-Z][a-z]{3,9}) opens with ([1-9]\d{0,2}) items, receives ([1-9]\d{0,2}), then ships ([1-9]\d{0,2})\.")
DISTRACTOR = re.compile(r"A shelf is numbered [1-9]\d{0,5}\.")
WORD = re.compile(r"[a-z]+")
NAMES = {
    "train":("Nora","Sorin","Amara","Bren","Daria","Felix","Loren","Mila","Ruben"),
    "dev":("Finch","Hale","Iris","Junia","Kellan","Linnea"),
    "near":("Cedar","Imani","Livia","Pavel","Sable","Vera"),
    "far":("Ansel","Eamon","Galen","Lucia","Maren","Silas"),
}
TEMPLATES = {
 "train":(
    ("How many items did {o} have at opening?", "At the start, what did {o} have?", "What was {o}'s initial stock?"),
    ("How many items did {o} have after receiving?", "What was {o}'s stock after delivery?", "For {o}, give the count before shipping."),
    ("How many items remain for {o} at closing?", "What is {o}'s final stock?", "Give what {o} has after shipping.")),
 "dev":(
    ("Count the opening items for {o}.", "Give the stock {o} had at the start."),
    ("Before shipping, count the stock for {o}.", "Just after delivery, give {o}'s count."),
    ("For {o}, find the stock at closing.", "Show what remains for {o} after shipping.")),
 "near":(
    ("State the initial count in {o}'s ledger.", "For {o}, report the stock marked opening."),
    ("Count {o}'s items between delivery and shipping.", "What did {o} hold after receiving the shipment?"),
    ("At the final count, how many items has {o} got?", "In {o}'s ledger, give the closing stock.")),
 "far":(
    ("How large was {o}'s inventory before any event?", "How many pieces had {o} prior to all movements?"),
    ("When the inbound load was unloaded but nothing had left, how much did {o} hold?", "What amount did {o} hold midway through the activity?"),
    ("Once every movement was complete, what quantity was in {o}'s possession?", "Report the items still in {o}'s hands when operations ended.")),
}


@dataclass(frozen=True)
class Pair:
    body: str
    perturbed: str
    questions: tuple[str,str]
    owner: int
    phases: tuple[int,int]
    gold: tuple[int,int]


def parse(body):
    if not isinstance(body,str) or len(body)>550:
        return None
    people=[]
    for s in re.findall(r"[^.]*\.",body):
        m=RECORD.fullmatch(s.strip())
        if not m:
            if DISTRACTOR.fullmatch(s.strip()):
                continue
            return None
        n,a,b,c=m.groups()
        a,b,c=map(int,(a,b,c))
        if n in [p[0] for p in people] or c>=a+b:
            return None
        people.append((n,(a,a+b,a+b-c)))
    if len(people)!=3 or not body.rstrip().endswith("."):
        return None
    return people


def pointer(question, people):
    hits=[i for i,(n,_) in enumerate(people) if re.search(r"\b"+re.escape(n)+r"\b",question,re.I)]
    return hits[0] if len(hits)==1 else None


def hidden(owner,phase):
    return (owner+phase)%3==2


def pairs(split, seed, size):
    r=random.Random(seed)
    rows=[]
    for index in range(size):
        names=r.sample(NAMES[split],3)
        while True:
            nums=[(a,b,c) for a,b,c in ((r.randint(12,190),r.randint(10,60),r.randint(5,45)) for _ in names)]
            vals=[(a,a+b,a+b-c) for a,b,c in nums]
            if len({v for row in vals for v in row})==9 and all(x>0 for row in vals for x in row):
                break
        fragments=[f"{n} opens with {a} items, receives {b}, then ships {c}." for n,(a,b,c) in zip(names,nums,strict=True)]
        body=" ".join(fragments)
        inserted=fragments.copy()
        inserted.insert(r.randrange(4),f"A shelf is numbered {r.randint(1,12000)}.")
        owner=index%3
        phases=tuple(r.sample(range(3),2))
        q=tuple(r.choice(TEMPLATES[split][j]).format(o=names[owner]) for j in phases)
        rows.append(Pair(body," ".join(inserted),q,owner,phases,tuple(vals[owner][j] for j in phases)))
    return rows


def x(question, people):
    owner=pointer(question,people)
    if owner is None:
        raise ValueError("one owner required")
    q=re.sub(r"\b"+re.escape(people[owner][0])+r"\b","entity",question.lower(),flags=re.I)
    words=WORD.findall(q)
    v=np.zeros(WIDTH+3,np.float32)
    for t in words+[a+" "+b for a,b in zip(words,words[1:])]:
        idx=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=4).digest(),"little")%WIDTH
        v[idx]=1
    v[WIDTH+owner]=1
    return v


def learn(X,y,size,seed):
    r=np.random.default_rng(seed)
    W=r.normal(0,.01,(X.shape[1],size)).astype(np.float32)
    b=np.zeros(size,np.float32)
    for _ in range(100):
        z=X@W+b
        z-=z.max(1,keepdims=True)
        p=np.exp(z)
        p/=p.sum(1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        p/=len(y)
        W-=.7*(X.T@p+.001*W)
        b-=.7*p.sum(0)
    return W,b


RULES=(r"\b(?:opening|start|initial)\b",
       r"\b(?:after receiving|after delivery|before shipping|between delivery and shipping)\b",
       r"\b(?:closing|final|remains?|after shipping)\b")


def rule_phase(q):
    out=[i for i,rule in enumerate(RULES) if re.search(rule,q,re.I)]
    return out[0] if len(out)==1 else None


def training(items, seed):
    xx,yy=[],[]
    full_x,full_y=[],[]
    for pair in items:
        people=parse(pair.body)
        for q,t in zip(pair.questions,pair.phases,strict=True):
            v=x(q,people)
            full_x.append(v)
            full_y.append(3*pair.owner+t)
            if not hidden(pair.owner,t):
                xx.append(v)
                yy.append(3*pair.owner+t)
    XX,YY=np.array(xx),np.array(yy)
    fullX,fullY=np.array(full_x),np.array(full_y)
    # Match row count by reducing the fully exposed control with a fixed train-only permutation.
    ix=np.random.default_rng(4001).permutation(len(fullX))[:len(XX)]
    return {"factor":learn(XX[:,:WIDTH],YY%3,3,seed),
            "joint":learn(XX,YY,9,seed),
            "joint_full":learn(fullX[ix],fullY[ix],9,seed)},len(XX)


def choose(mode,q,people,weights):
    if people is None:
        return None
    if mode=="no_question":
        return 0,2
    owner=pointer(q,people)
    if owner is None:
        return None
    if mode=="rule":
        t=rule_phase(q)
        return None if t is None else (owner,t)
    w,b=weights[mode]
    val=x(q,people)
    if mode=="factor":
        return owner,int(np.argmax(val[:WIDTH]@w+b))
    label=int(np.argmax(val@w+b))
    return label//3,label%3


def measure(data, conf, modes):
    accum={}
    for mode in modes:
        d=Counter(pairs=len(data))
        for row in data:
            p,p2=parse(row.body),parse(row.perturbed)
            pair_ok=True
            stable=True
            for q,t,g in zip(row.questions,row.phases,row.gold,strict=True):
                a=choose(mode,q,p,conf)
                a2=choose(mode,q,p2,conf)
                answer=p[a[0]][1][a[1]] if a is not None else None
                status="right" if answer==g else "abstain" if answer is None else "wrong"
                d[status]+=1
                d["hidden_total"]+=int(hidden(row.owner,t))
                d["hidden_right"]+=int(hidden(row.owner,t) and status=="right")
                d["owner_ok"]+=int(a is not None and a[0]==row.owner)
                d["phase_ok"]+=int(a is not None and a[1]==t)
                stable&=a==a2
                pair_ok&=status=="right"
            d["pair_right"]+=int(pair_ok)
            d["pair_stable_with_distractor"]+=int(stable)
        accum[mode]=d
    return accum


def run(out, checkpoint):
    start=time.process_time()
    tr=pairs("train",71,420)
    panels={k:pairs(k,s,180) for k,s in (("dev",198),("near",471),("far",922))}
    weights={}
    scores={}
    sizes={}
    for seed in (7,23,41):
        bank,n=training(tr,seed)
        sizes[seed]=n
        for mode,(w,b) in bank.items():
            weights[f"{seed}_{mode}_w"]=w
            weights[f"{seed}_{mode}_b"]=b
    np.savez_compressed(checkpoint,**weights)
    with np.load(checkpoint,allow_pickle=False) as f:
        for seed in (7,23,41):
            bank={m:(f[f"{seed}_{m}_w"],f[f"{seed}_{m}_b"]) for m in ("factor","joint","joint_full")}
            scores[seed]={k:measure(p,bank,(*bank,"rule","no_question")) for k,p in panels.items()}
    result={"train_used":sizes,"parameters":{k:int(w.size+b.size) for k,(w,b) in bank.items()},
            "panels":scores,"cpu_s":time.process_time()-start,
            "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "checkpoint_bytes":checkpoint.stat().st_size}
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
