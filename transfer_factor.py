"""Train separate participant-role and assertion heads on fictional transfers."""
from collections import Counter
from dataclasses import dataclass
from random import Random

NAMES=("mira","tova","baran","nadia","loren","milan","selma","ivan")
HOLD=("tegan","mikel","nisha","celia","daria","sunil","bruno","alina")
TRAIN={
 "active":"{a} moved {n} boxes to {b}",
 "source":"{n} boxes moved from {a} to {b}",
 "receive":"{b} received {n} boxes from {a}",
 "agent":"by {a} , {n} boxes were sent to {b}",
 "forward":{
  0:"{a} moved {n} boxes to {b}",
  1:"{b} received {n} boxes from {a}",
 },
}
TEST={
 "receiver-front":"to {b} , {a} moved {n} boxes",
 "double-marker":"to {b} , {n} boxes were sent from {a}",
 "recipient-passive":"{b} was sent {n} boxes by {a}",
 "backward-chain":"from {a} , {b} received {n} boxes",
 "explicit-alias":"{n} boxes went from {a} to {b}",
 "unknown-verb":"{a} donated {n} boxes to {b}",
}
FORMS=("flat","ordinal","factor")


@dataclass(frozen=True)
class Clause:
    text:str
    sender:str
    recipient:str
    factual:bool


def make(seed,family,*,training=False,scope="bare"):
    r=Random(seed)
    a,b=r.sample(NAMES if training else HOLD,2)
    source=TRAIN if training else TEST
    p=source[family]
    if isinstance(p,dict):
        p=p[seed%2]
    text=p.format(a=a,b=b,n=r.randrange(1,21))
    if scope=="neg":
        text="the report did not confirm that "+text
    elif scope=="quote":
        text="the report mentioned that "+text+" in a claim later denied"
    elif scope=="hypo":
        text="it was proposed that "+text+" but no transfer occurred"
    return Clause(text,a,b,scope=="bare")


def features(k,people,person,mode):
    words=k.split()
    tokens=[("$Q" if w==person else "$O" if w in people else "$N" if w.isdigit() else w)
            for w in words]
    out=Counter(("bias",))
    out.update("w:"+x for x in tokens)
    if mode=="flat":
        return out
    pos=tokens.index("$Q")
    other=tokens.index("$O")
    if mode=="ordinal":
        out.update(("first:%s"%(pos<other),*(f"p{k}:{t}" for k,t in enumerate(tokens))))
        return out
    # The words next to the candidate span are shared across all global orders.
    left=tokens[pos-1] if pos else "@start"
    right=tokens[pos+1] if pos+1<len(tokens) else "@end"
    middle=tokens[min(pos,other)+1:max(pos,other)]
    out=Counter(("bias",f"candidate-left:{left}",f"candidate-right:{right}",
                 f"before-number:{pos<tokens.index('$N')}",
                 f"other-left:{tokens[other-1] if other else '@start'}"))
    out.update("candidate_left_bigram:"+a+"/"+b for a,b in
               zip(tokens[max(0,pos-2):pos+1],tokens[max(0,pos-2)+1:pos+2]))
    # These assertion cues don't carry a fixed argument order.
    out.update("global:"+t for t in set(tokens) if t not in ("$N","$Q","$O"))
    return out


def logistic(samples,seed):
    import numpy as np
    vocab=tuple(sorted(set(k for f,y in samples for k in f)))
    x=np.asarray([[f[k] for k in vocab] for f,y in samples],float)
    y=np.asarray([y for f,y in samples],float)
    w=np.random.default_rng(seed).normal(0,.02,len(vocab))
    for _ in range(170):
        p=1/(1+np.exp(-np.clip(x@w,-50,50)))
        w-=.65*(x.T@(p-y)/len(x)+.003*w)
    return dict(zip(vocab,w.tolist()))


def train(cases,seed,mode):
    role=[]
    scope=[]
    for c in cases:
        p=(c.sender,c.recipient)
        for person in p:
            f=features(c.text,p,person,mode)
            if c.factual:
                role.append((f,int(person==c.sender)))
            scope.append((f,int(c.factual)))
    return dict(role=logistic(role,seed),scope=logistic(scope,seed+1),mode=mode)


def activation(w,f):
    return sum(x*w.get(k,0.) for k,x in f.items())


def predict(c,w,*,scope=True,gate=0.):
    # The experiment is given the two participant spans as side information.
    a,b=sorted((c.sender,c.recipient))
    fs=[features(c.text,(a,b),r,w["mode"]) for r in (a,b)]
    if scope and min(activation(w["scope"],f) for f in fs)<gate:
        return None
    ga,gb=(activation(w["role"],f) for f in fs)
    return a if ga>=gb else b
