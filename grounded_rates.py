"""Scratch query classifier with scope/units-checked programs for constant-rate problems."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import resource
import time
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from train import atomic_npz

UNITS={"l":("volume",Q(1)), "ml":("volume",Q(1,1000)),
       "m":("length",Q(1)), "cm":("length",Q(1,100)),
       "min":("time",Q(1)), "h":("time",Q(60))}
ROLES=("start","goal","rate","run")
TARGETS=("gain","current","left","time")
N=r"\d{1,6}(?:\.\d{1,4})?"
U=r"(?:ml|cm|min|l|m|h)"
QUANTITY=re.compile(rf"(?P<n>{N}) (?P<u>{U})(?:\s*(?:/| per )\s*(?P<den>min|h))?",re.I)
SUBJ=r"(?P<name>[A-Z][a-z]{2,17})"
PREFIX={
    "start":rf"{SUBJ} (?:started at|initially held|began with|was already at) ",
    "goal":rf"{SUBJ} (?:has a target of|must reach|aims for|is meant to reach) ",
    "rate":rf"{SUBJ} (?:gains|adds|takes in|advances by) ",
    "run":rf"{SUBJ} (?:ran for|operated for|continued for|was active for) ",
}
PATTERNS={k:re.compile(rf"{p}(?P<q>{QUANTITY.pattern})",re.I) for k,p in PREFIX.items()}
FULL_QUERY=re.compile(rf"(?P<q>[^?\n]{{1,125}})\? Reply in (?P<u>{U})\.",re.I)
NAME=re.compile(r"\b[A-Z][a-z]{2,17}\b")
KEYWORDS={
    "gain":r"\b(?:gained|added|increase|accumulated)\b",
    "current":r"\b(?:currently|now|present|ending)\b",
    "left":r"\b(?:left|shortfall|remaining|missing)\b",
    "time":r"\b(?:time|duration|longer|minutes)\b",
}


@dataclass(frozen=True)
class Fact:
    role:str
    name:str
    dim:str
    amount:Q
    index:int
    lexeme:str


@dataclass(frozen=True)
class Case:
    text:str
    target:str | None
    value:Q | None
    group:str


def query(line):
    found=FULL_QUERY.fullmatch(line)
    return (found["q"],found["u"].lower()) if found else None


def keyword(s):
    if re.search(KEYWORDS["time"],s,re.I):
        return "time"
    matches=[k for k in TARGETS[:-1] if re.search(KEYWORDS[k],s,re.I)]
    return matches[0] if len(matches)==1 else None


def typed(line,index):
    for role,pattern in PATTERNS.items():
        m=pattern.fullmatch(line)
        if not m:
            continue
        dim,scale=UNITS[m["u"].lower()]
        den=m["den"].lower() if m["den"] else None
        if role=="run" and (dim!="time" or den):
            return None
        if role=="rate" and (dim=="time" or not den):
            return None
        if role in ("start","goal") and (dim=="time" or den):
            return None
        return Fact(role,m["name"].lower(),dim,scale*Q(m["n"])/(UNITS[den][1] if den else 1),index,m["q"])
    return None


def verified(text,target):
    if target not in TARGETS or len(text)>2000 or "\n" not in text:
        return None
    *body,last=text.splitlines()
    q=query(last)
    if not q or not 4<=len(body)<=12:
        return None
    # Do not silently ignore a clause. It could qualify the rate or target.
    facts=[typed(line.rstrip("."),i) if line.endswith(".") else None for i,line in enumerate(body)]
    if any(f is None for f in facts):
        return None
    subjects={f.name for f in facts}
    mentions={m.lower() for m in NAME.findall(q[0])}&subjects
    if len(mentions)!=1:
        return None
    chosen=next(iter(mentions))
    subject=[f for f in facts if f.name==chosen]
    if len(subject)!=4 or {f.role for f in subject}!=set(ROLES):
        return None
    fs={f.role:f for f in subject}
    start,goal,rate,run=(fs[r] for r in ROLES)
    outdim,scale=UNITS[q[1]]
    if len({f.dim for f in (start,goal,rate)})!=1 or outdim!=("time" if target=="time" else start.dim):
        return None
    if rate.amount<=0 or goal.amount<start.amount or start.amount+rate.amount*run.amount>goal.amount:
        return None
    refs={r:{"line":fs[r].index+1,"literal":fs[r].lexeme,"in_base_units":str(fs[r].amount)} for r in ROLES}
    growth=rate.amount*run.amount
    current=start.amount+growth
    left=goal.amount-current
    values=(growth,current,left,left/rate.amount)
    formulas=("rate * run","start + rate * run","goal - (start + rate * run)","(goal - (start + rate * run)) / rate")
    return {"value":str(values[TARGETS.index(target)]/scale),"unit":q[1],"program":formulas[TARGETS.index(target)],"sources":refs}


def loose(text,target):
    """First recognized value per role; no subject, ambiguity, or unit checks."""
    if target not in TARGETS or "\n" not in text:
        return None
    *body,last=text.splitlines()
    q=query(last)
    if not q:
        return None
    fs={}
    for i,line in enumerate(body):
        f=typed(line.rstrip("."),i)
        if f:
            fs.setdefault(f.role,f.amount)
    if len(fs)!=4 or fs["rate"]==0:
        return None
    a,b,c,d=(fs[r] for r in ROLES)
    g=c*d
    return (g,a+g,b-a-g,(b-a-g)/c)[TARGETS.index(target)]/UNITS[q[1]][1]


# Training and held-out groups split by complete query frames and fact order.
FRAMES={
    "train":[("How much has {s} gained","What is {s} holding currently","How much is left for {s}","How much time does {s} still need"),
             ("What got added to {s}","Where is {s} now","What remains missing for {s}","How many minutes longer does {s} need"),
             ("What increase did {s} make","What is the ending amount for {s}","What is the remaining amount for {s}","What additional duration does {s} need"),
             ("How much has {s} accumulated","What is {s}'s present total","What shortfall does {s} face","How much longer must {s} operate")],
    "dev":[("What was the increase for {s}","What does {s} currently contain","How much remains missing from {s}","How much time until {s} reaches its aim"),
           ("What quantity got added to {s}","What quantity is {s} at now","What is the shortfall for {s}","What duration remains for {s}")],
    "test":[("What amount did {s} take in during operation","Where did {s} finish","What amount is still to go for {s}","When will {s} hit the target from here"),
            ("How much did {s} gain during the run","What is inside {s} at this point","By how much does {s} fall short","How much operating time does {s} need from here"),
            ("What increase took place on {s}","What total has {s} reached","How much stays unfilled on {s}","For how long must {s} keep going")],
}
FORMS=(("started at","has a target of","gains","ran for"),("initially held","must reach","adds","operated for"),
       ("began with","aims for","takes in","continued for"),("was already at","is meant to reach","advances by","was active for"))
ORDERS={"train":(0,1,2,3),"dev":(2,3,0,1),"test":(1,3,2,0)}
SUBJECTS={"train":("Avery","Blair"),"dev":("Cameron","Drew"),"test":("Ellis","Finley")}


def facts(lexemes,s,form,order):
    return [f"{s} {FORMS[form][i]} {lexemes[i]}." for i in order]


def panel(part):
    rng=np.random.default_rng({"train":917,"dev":631,"test":831}[part])
    lot=[]
    for frame,queries in enumerate(FRAMES[part]):
        for scenario in range(24):
            s,other=SUBJECTS[part][scenario%2],SUBJECTS[part][1-scenario%2]
            a=int(rng.integers(2,24)); speed=int(rng.integers(1,8)); dur=int(rng.integers(1,7))
            leftover=int(rng.integers(4,32)); g=speed*dur; goal=a+g+leftover
            u,v=("l","ml") if scenario%4<2 else ("m","cm")
            k=1000 if u=="l" else 100
            # True values are generated independently of parser/solver.
            form=(0 if part=="train" else 1 if part=="dev" else 2)+scenario%2
            denom="min" if scenario%3 else "h"
            rr=speed*k*(60 if denom=="h" else 1)
            literals=(f"{a} {u}",f"{goal*k} {v}",f"{rr} {v}/{denom}",
                      f"{dur} min" if scenario%2 else "0.25 h")
            # Use an exactly representable fractional hour, not rounded minutes.
            if scenario%2==0:
                dur=15
                g=speed*dur
                goal=a+g+leftover
                literals=(literals[0],f"{goal*k} {v}",literals[2],"0.25 h")
            body=facts(literals,s,form,ORDERS[part])
            if scenario%3:
                extra=facts((f"1 {u}",f"25 {u}",f"2 {u}/min","2 min"),other,form,ORDERS[part])
                if scenario%3==1:
                    body=extra+body
                else:
                    body=[x for pair in zip(extra,body) for x in pair]
            for j,target in enumerate(TARGETS):
                unit="h" if j==3 and scenario%2 else "min" if j==3 else v if scenario%2 else u
                base=(Q(g),Q(a+g),Q(leftover),Q(leftover,speed))[j]
                expected=base/UNITS[unit][1]
                text="\n".join(body+[queries[j].format(s=s)+f"? Reply in {unit}."])
                lot.append(Case(text,target,expected,f"{frame}:{scenario}"))
    return lot


def adversarials(supported):
    # Counterfactuals and ambiguity; all preserve the question's displayed unit.
    out=[]
    for idx in (0,4,9,16,27,40,57,68,93,111,124,159):
        case=supported[idx]
        body=case.text.splitlines()
        selected=next(m.lower() for m in NAME.findall(query(body[-1])[0]) if m.lower() in {"ellis","finley"})
        f=next(typed(x.rstrip("."),i) for i,x in enumerate(body[:-1]) if
               (p:=typed(x.rstrip("."),i)) and p.name==selected and p.role=="rate")
        for kind,line in (("conflicting-rate",f"{f.name.capitalize()} gains 71 {f.dim=='volume' and 'l' or 'm'}/min."),
                          ("negated-rate",f"{f.name.capitalize()} did not gain at a constant rate."),
                          ("mixed-unit",body[f.index].replace(f.lexeme,"7 min"))):
            new=body[:-1]+[line]+body[-1:] if kind!="mixed-unit" else body[:f.index]+[line]+body[f.index+1:]
            out.append(Case("\n".join(new),case.target,None,kind))
    return out


def encoder(question,unit,dim=768):
    question=re.sub(r"(?<!^)(?<![A-Za-z])([A-Z][a-z]{2,17})(?![A-Za-z])","ENTITY",question)
    words=question.lower().split()
    joined=" ".join(words)
    features=["w:"+w for w in words]+["c:"+joined[i:i+3] for i in range(len(joined)-2)]
    features+=["unit_is_time"]*4 if UNITS[unit][0]=="time" else ["unit_is_not_time"]*4
    x=np.zeros(dim)
    for f in features:
        i=int.from_bytes(hashlib.blake2s(f.encode(),digest_size=4).digest(),"little")%dim
        x[i]+=1
    return x/max(1.,np.linalg.norm(x))


def fit(data,seed):
    rng=np.random.default_rng(seed)
    x=np.stack([encoder(*query(c.text.splitlines()[-1])) for c in data])
    labels=np.array([TARGETS.index(c.target) for c in data])
    w=rng.normal(0,.01,(x.shape[1],4))
    for _ in range(130):
        z=x@w
        p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(x)),labels]-=1
        w-=3*(x.T@p/len(x)+.001*w)
    return w


def predict(text,w):
    z=encoder(*query(text.splitlines()[-1]))@w
    p=np.exp(z-z.max());p/=p.sum()
    i=int(p.argmax())
    return TARGETS[i],float(p[i])


def assess(data,solve,*,case_aware=False):
    stats={"valid":0,"correct":0,"wrong":0,"missed":0,"invalid":0,"false_accept":0,
           "all_four_correct":0,"question_groups":0}
    groups={}
    for c in data:
        answer=solve(c if case_aware else c.text)
        if c.value is None:
            stats["invalid"]+=1
            stats["false_accept"]+=answer is not None
        else:
            stats["valid"]+=1
            outcome="missed" if answer is None else "correct" if answer==c.value else "wrong"
            stats[outcome]+=1
            groups.setdefault(c.group,[]).append(outcome=="correct")
    stats["question_groups"]=len(groups)
    stats["all_four_correct"]=sum(len(v)==4 and all(v) for v in groups.values())
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--weights",required=True,type=Path)
    cli=p.parse_args()
    t,cpu=time.perf_counter(),time.process_time()
    train,dev,test=(panel(part) for part in ("train","dev","test"))
    invalid=adversarials(test)
    def kw(t):
        return keyword(query(t.splitlines()[-1])[0])
    def result(t,k):
        row=verified(t,k)
        return Q(row["value"]) if row else None
    rows={"fixed_regex_loose":assess(test+invalid,lambda t:loose(t,kw(t))),
          "fixed_regex_verified":assess(test+invalid,lambda t:result(t,kw(t))),
          "oracle_target_verified":assess(test,lambda c:result(c.text,c.target),case_aware=True)}
    thresholds=(0.,.45,.60,.75,.90)
    for seed in (83,247,613):
        w=fit(train,seed)
        atomic_npz(cli.weights/f"grounded-rates-{seed}.npz",{"weights":w,"meta":json.dumps({"seed":seed,"schema":1})})
        def solution(t,h):
            k,s=predict(t,w)
            return result(t,k) if s>=h else None
        d=[assess(dev,lambda t:solution(t,h)) for h in thresholds]
        j=max(range(len(d)),key=lambda i:(d[i]["correct"]-2*d[i]["wrong"],thresholds[i]))
        rows[f"learned_{seed}"]={"raw":assess(test+invalid,lambda t:solution(t,0.)),
                                  "dev_candidates":[[h,x] for h,x in zip(thresholds,d)],"chosen_threshold":thresholds[j],
                                  "chosen":assess(test+invalid,lambda t:solution(t,thresholds[j]))}
    cli.out.write_text(json.dumps({"cases":{"train":len(train),"dev":len(dev),"test":len(test),"unsupported":len(invalid)},
                                    "score":rows,"cpu_s":time.process_time()-cpu,"wall_s":time.perf_counter()-t,
                                    "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2)+"\n")


if __name__=="__main__":
    main()
