"""Three-way event stance and split-calibrated sets, not certified assertions."""
from collections import Counter
from math import ceil
from random import Random
import numpy as np

LABELS=("confirmed","denied","uncertain")
GROUPS=(
    ("confirmed","the clerk confirmed that {event}."),
    ("confirmed","official records state that {event}."),
    ("confirmed","{event}, and the report says it happened."),
    ("denied","it was confirmed that {event} did not occur."),
    ("denied","{event} was explicitly ruled out."),
    ("denied","the clerk denied that {event} happened."),
    ("uncertain","it is not known whether {event}."),
    ("uncertain","a report suggested that {event}, but this remains unverified."),
    ("uncertain","whether {event} happened is unresolved."),
)
SHIFT=(
    ("confirmed","no record was copied, but {event} was independently affirmed."),
    ("confirmed","the clerk verified the following entry: {event}."),
    ("confirmed","the clerk rejected rumors before affirming {event}."),
    ("denied","{event} was on a proposal which was abandoned before execution."),
    ("denied","a later investigation established {event} never took place."),
    ("denied","the entry {event} was retracted as a false claim."),
    ("uncertain","the possibility that {event} was not excluded."),
    ("uncertain","nobody has established one way or the other whether {event}."),
    ("uncertain","no independent evidence supports or rejects the claim that {event}."),
)
ADVERBS=("", "Today, ", "In a dated entry, ", "After review, ")


def example(seed,group):
    rng=Random(seed)
    a,b=rng.sample(("dan","neha","igor","rita","tova","alan","mira","lena"),2)
    num=rng.randrange(1,10)
    label,form=group
    body=f"{a} sent {b} {num} grams"
    text=ADVERBS[seed%len(ADVERBS)]+form.format(event=body)
    i=text.index(body)
    return text,(i,i+len(body)),label,num


def features(data,mode):
    text,(a,b),_,_=data
    left=text[:a].lower().split()
    right=text[b:].lower().split()
    f=Counter(["bias"])
    if mode=="bag":
        f.update("word:"+x.strip(".,:") for x in (left+right))
    else:
        for key,block in (("before",left),("after",right)):
            here=[x.strip(".,:") for x in block if x.strip(".,:")]
            f.update(f"{key}:{x}" for x in here)
            f.update(f"{key}:{x}/{y}" for x,y in zip(here,here[1:]))
    return f


def train(examples,model,seed):
    f=[features(x,model) for x in examples]
    vocab=tuple(sorted({k for z in f for k in z}))
    data=np.array([[z[i] for i in vocab] for z in f],float)
    y=np.eye(3)[[LABELS.index(r[2]) for r in examples]]
    params=np.random.default_rng(seed).normal(0,.02,(len(vocab),3))
    for _ in range(150):
        z=data@params
        p=np.exp(z-z.max(axis=1,keepdims=True))
        w=p/p.sum(axis=1,keepdims=True)
        params-=.58*(data.T@(w-y)/len(data)+.007*params)
    return {"mode":model,"weights":dict(zip(vocab,params.tolist()))}


def probabilities(e,m):
    f=features(e,m["mode"])
    z=np.array([sum(m["weights"][k][l]*v for k,v in f.items() if k in m["weights"])
                for l in range(3)])
    p=np.exp(z-max(z))
    return p/sum(p)


def threshold(scores,alpha):
    if not scores or not 0<alpha<1:
        raise ValueError("nonempty calibration scores and 0<alpha<1 required")
    s=sorted(scores)
    rank=ceil((len(s)+1)*(1-alpha))
    return 1.0 if rank>len(s) else s[rank-1]


def calibrate(rows,m,alpha,conditional=False):
    scores={x:[] for x in LABELS} if conditional else {"global":[]}
    for row in rows:
        label=row[2]
        p=probabilities(row,m)
        scores[label if conditional else "global"].append(float(1-p[LABELS.index(label)]))
    return {k:threshold(v,alpha) for k,v in scores.items()}


def prediction(p,q):
    return tuple(x for i,x in enumerate(LABELS) if 1-p[i]<=q.get(x,q.get("global")))


def directions(options):
    chosen=set()
    if any(x in options for x in ("confirmed","uncertain")):
        chosen.add(1)
    if any(x in options for x in ("denied","uncertain")):
        chosen.add(0)
    return chosen
