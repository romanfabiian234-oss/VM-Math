"""Factor the semantics of numeric queries into operand pointers and direction."""
import argparse
import hashlib
import itertools
import json
import re
import resource
import time
from pathlib import Path
from typing import NamedTuple
import numpy as np
from train import atomic_npz

ALIASES=(("start","opening","initial"),("current","present","latest"),("goal","target","required"))
SLOTS={alias:i for i,group in enumerate(ALIASES) for alias in group}
ANCHOR=re.compile(r"\b(?:"+"|".join(SLOTS)+r") reading\b",re.I)
PAIRS=list(itertools.permutations(range(3),2))
PROGRAMS=[(i,) for i in range(3)]+PAIRS
# Each comparison frame has an independently explicit answer orientation.
FRAMES={
  "train":(("Read the {a} reading", "Report the {a} reading", "What is the {a} reading"),
           (("Subtract the {b} reading from the {a} reading",1),
            ("Take the {a} reading minus the {b} reading",0),
            ("Remove the {b} reading from the {a} reading",1),
            ("Compute the {a} reading less the {b} reading",0))),
  "dev":(("Give the {a} reading alone", "State the {a} reading"),
         (("Deduct the {b} reading from the {a} reading",1),
          ("Calculate the {a} reading minus the {b} reading",0))),
  "test":(("Which value is entered as the {a} reading", "Show only the {a} reading"),
          (("How much more is the {a} reading than the {b} reading",0),
           ("Find what is left after taking the {b} reading away from the {a} reading",1),
           ("What remains when the {b} reading is deducted from the {a} reading",1),
           ("By how much does the {a} reading exceed the {b} reading",0),
           ("From the {a} reading, subtract the {b} reading",0),
           ("The {b} reading is subtracted; the {a} reading is the starting operand",1))),
}


class Case(NamedTuple):
    question:str
    gold:tuple | None
    group:str
    values:tuple


def subset(part):
    idx=("train","dev","test").index(part)
    a,b=FRAMES[part]
    rows=[]
    rng=np.random.default_rng(627+idx)
    for j,pat in enumerate(a):
        for x in range(3):
            vals=tuple(int(v) for v in rng.choice(151,3,replace=False))
            rows.append(Case(pat.format(a=ALIASES[x][idx])+"?",(x,),f"read-{j}-{x}",vals))
    for j,(pat,_) in enumerate(b):
        for x,y in PAIRS:
            # Swap operands while leaving all other words and values identical.
            pair_rng=np.random.default_rng(10000*idx+100*j+10*min(x,y)+max(x,y))
            vals=tuple(int(v) for v in pair_rng.choice(241,3,replace=False))
            grp=f"diff-{j}-{min(x,y)}-{max(x,y)}"
            rows.append(Case(pat.format(a=ALIASES[x][idx],b=ALIASES[y][idx])+"?",(x,y),grp,vals))
    return rows


def abstention_panel():
    prompts=("Is the latest reading lower than the initial reading?",
             "What is the relationship between the latest reading and the required reading?",
             "What about the initial reading up to the latest reading?",
             "Which was certified, the most recent reading or the default reading?",
             "Ignore the required reading; give the squared initial reading?",
             "What is the latest reading plus the initial reading?",
             "Show only the middle reading?",
             "From the prior reading, subtract the last reading?",
             "Is the current reading or the required reading preferred?",
             "How far apart are the required reading and the latest reading?",
             "What is twice the latest reading?",
             "Is the latest reading below zero?")
    return [Case(p,None,f"unsupported-{i}",(8,13,34)) for i,p in enumerate(prompts)]


def parse(q):
    found=tuple(SLOTS[m[0].lower().split()[0]] for m in ANCHOR.finditer(q))
    return found


def normalize(q,keep_ids):
    return ANCHOR.sub(lambda m:f"slot{SLOTS[m[0].lower().split()[0]]}" if keep_ids else "slot",q.lower())


def feature(q,kind,dim=1536):
    phrase=normalize(q,kind!="pointer")
    tokens=re.findall(r"\w+",phrase)
    fs=["w:"+w for w in tokens]
    if kind!="bag":
        fs+=["w2:"+a+" "+b for a,b in zip(tokens,tokens[1:])]
        fs+=["c:"+phrase[i:i+3] for i in range(len(phrase)-2)]
        fs+=["first:"+w for w in tokens[:2]]+["last:"+w for w in tokens[-2:]]
    x=np.zeros(dim)
    for f in fs:
        i=int.from_bytes(hashlib.blake2s(f.encode(),digest_size=4).digest(),"little")%dim
        x[i]+=1
    return x/max(1.,np.linalg.norm(x))


def label(c,kind):
    if kind!="pointer":
        return PROGRAMS.index(c.gold)
    slots=parse(c.question)
    return 0 if len(c.gold)==1 else 1 if c.gold==slots else 2


def fit(data,kind,seed):
    rng=np.random.default_rng(seed)
    x=np.stack([feature(c.question,kind) for c in data])
    y=np.asarray([label(c,kind) for c in data])
    w=rng.normal(0,.01,(x.shape[1],3 if kind=="pointer" else len(PROGRAMS)))
    for _ in range(240):
        z=x@w
        p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(x)),y]-=1
        w-=4*(x.T@p/len(x)+.001*w)
    return w


def predict(q,w,kind,threshold):
    slots=parse(q)
    if len(slots) not in (1,2) or len(set(slots))!=len(slots):
        return None
    z=feature(q,kind)@w
    p=np.exp(z-z.max());p/=p.sum()
    i=int(p.argmax())
    if p[i]<threshold:
        return None
    if kind!="pointer":
        result=PROGRAMS[i]
        return result if set(result)==set(slots) else None
    if i==0:
        return slots if len(slots)==1 else None
    if len(slots)!=2:
        return None
    return slots if i==1 else slots[::-1]


def cue(q):
    slots=parse(q)
    if len(slots)==1 and re.match(r"(?i)^(?:read|report|show only|give|state|what is|which value)",q):
        return slots
    if len(slots)==2:
        if re.match(r"(?i)^from ",q) and re.search(r"(?i)\bsubtract\b",q):
            return slots
        if re.search(r"(?i)\b(?:more .* than|minus|less the|exceed)\b",q):
            return slots
        if re.search(r"(?i)\b(?:subtract|deduct|remove|taking|deducted)\w*\b.*\bfrom\b",q):
            return slots[::-1]
    return None


def evaluate(data,solver):
    stats=dict(correct=0,wrong=0,missed=0,valid=0,invalid=0,false_accept=0,contrast_pairs=0,contrast_both=0)
    groups={}
    families={}
    for c in data:
        pred=solver(c.question)
        if c.gold is None:
            stats["invalid"]+=1
            stats["false_accept"]+=pred is not None
            continue
        stats["valid"]+=1
        flag="missed" if pred is None else "correct" if pred==c.gold else "wrong"
        stats[flag]+=1
        key="-".join(c.group.split("-")[:2])
        family=families.setdefault(key,dict(correct=0,wrong=0,missed=0))
        family[flag]+=1
        if len(c.gold)==2:
            groups.setdefault(c.group,[]).append(flag=="correct")
    stats["contrast_pairs"]=len(groups)
    stats["contrast_both"]=sum(len(flags)==2 and all(flags) for flags in groups.values())
    stats["by_family"]=families
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--weights",required=True,type=Path)
    cli=p.parse_args()
    clock,cpu=time.perf_counter(),time.process_time()
    tr,dv,te=(subset(x) for x in ("train","dev","test"))
    bad=abstention_panel()
    rows={"direction_rule":evaluate(te+bad,cue)}
    for kind in ("bag","ordered","pointer"):
        rows[kind]=[]
        for seed in (61,307,823):
            w=fit(tr,kind,seed)
            atomic_npz(cli.weights/f"relation-{kind}-{seed}.npz",{"weights":w,"meta":json.dumps({"seed":seed,"kind":kind,"schema":1})})
            def scored(rows,h):
                return evaluate(rows,lambda q:predict(q,w,kind,h))
            dh=[(h,scored(dv,h)) for h in (0,.4,.55,.7,.85,.95)]
            thresh=max(dh,key=lambda pair:(pair[1]["correct"]-2*pair[1]["wrong"],pair[0]))[0]
            rows[kind].append({"seed":seed,"threshold":thresh,"dev":dh,"ungated":scored(te+bad,0),"gated":scored(te+bad,thresh)})
    cli.out.write_text(json.dumps({"case_counts":[len(tr),len(dv),len(te),len(bad)],"scores":rows,
                                    "cpu_s":time.process_time()-cpu,"wall_s":time.perf_counter()-clock,
                                    "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2)+"\n")


if __name__=="__main__":
    main()
