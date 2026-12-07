"""Strict word-to-order adapter for BBH Logical Deduction; test data never used for training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import resource
import time

from ordered_objects import solve as order

NAMES=("three","five","seven")
OPTION=re.compile(r"^\(([A-G])\)\s+(.+)$")
VERB=re.compile(r"^(.*?)\s+(?:is|was|finished|placed|ranked)\s+(.+)$")
ORD={x:i for i,x in enumerate(("first","second","third","fourth","fifth","sixth","seventh"))}
FORWARD=("to the left of","left of","cheaper than","less expensive than","older than",
         "ahead of","before","above","ranked higher than")
BACKWARD=("to the right of","right of","more expensive than","younger than","newer than",
          "behind","after","below","ranked lower than")


def normalize(name,enhanced=False):
    name=re.sub(r"^(?:the|a|an) " if enhanced else r"^the ","",name.strip().lower())
    if not re.fullmatch(r"[a-z0-9]+(?:[ -][a-z0-9]+){0,8}",name):
        raise ValueError("object_name")
    return name


def statement(t,enhanced=False):
    t=t.strip().rstrip(".")
    m=(re.fullmatch(r"^(.*?)\s+(?:is|are|was|were|finished|placed|ranked)\s+(.+)$",t) if enhanced else VERB.fullmatch(t))
    if not m:
        raise ValueError("predicate")
    return normalize(m[1],enhanced),re.sub(r"^the ","",m[2].lower().strip())


def position(p,n,relative_from_end=False):
    if p in ("leftmost","cheapest","oldest","first place","first"):
        return 0
    if p in ("rightmost","most expensive","newest","youngest","last place","last"):
        return n-1
    if p in ("middle","center","centre","in the middle","in the center","in the centre"):
        return n//2
    if p.startswith("in "):
        p=re.sub(r"^in (?:the )?","",p)
    for o,i in ORD.items():
        if i>=n:continue
        if relative_from_end and i>=1 and p in (o+"-to-last",o+" to last"):
            return n-1-i
        if p in (o,o+" place",o+" from the left",o+" cheapest",o+"-cheapest",
                 o+" oldest",o+"-oldest"):
            return i
        if p in (o+" from the right",o+" most expensive",o+"-most expensive",
                 o+" newest",o+"-newest",o+" youngest",o+"-youngest"):
            return n-1-i
    raise ValueError("unrecognized_position")


def parse(text,n,enhanced=False):
    if len(text)>4500 or text.count("Options:")!=1:
        raise ValueError("envelope")
    stem,opts=text.split("Options:")
    m=[OPTION.fullmatch(row.strip()) for row in opts.strip().splitlines()]
    if len(m)!=n or any(x is None for x in m):
        raise ValueError("option_format")
    labels=[x[1] for x in m]
    if labels!=list("ABCDEFG"[:n]):
        raise ValueError("option_labels")
    options=[(x[1],*statement(x[2],enhanced)) for x in m]
    names=[name for _,name,_ in options]
    if len(set(names))!=n:
        raise ValueError("option_objects")
    ids={name:i for i,name in enumerate(names)}
    pos=[(label,ids[name],position(predicate,n,enhanced>=2)) for label,name,predicate in options]
    if len({p for _,_,p in pos})!=1:
        raise ValueError("option_must_ask_same_rank")
    sentences=[s.strip() for s in stem.strip().split(".") if s.strip()]
    if not n<=len(sentences)<=n+3:
        raise ValueError("stem_shape")
    # Treat only recognizable scaffolding and an exact entity list as an introduction.
    begin=0
    verified_entities=False
    for i,s in enumerate(sentences):
        if re.fullmatch(r"The following paragraphs each describe a set of [a-z]+ objects arranged in a fixed order",s,re.I) or s=="The statements are logically consistent within each paragraph":
            begin=i+1
            continue
        if ":" in s and i<=2:
            prefix,suffix=s.split(":",1)
            listed=[normalize(x,enhanced) for x in re.split(r",\s*(?:and\s+)?|\s+and\s+",suffix.strip())]
            if len(listed)==n and set(listed)==set(names) and re.search(r"\b(?:are|were|objects|books|birds|fruit|fruits|vehicles|golfers)\b",prefix,re.I):
                begin=i+1
                verified_entities=True
                break
        break
    if enhanced and not verified_entities:
        raise ValueError("entity_inventory_not_verified")
    if begin==0 or not 1<=len(sentences)-begin<=n+2:
        raise ValueError("intro_or_clue_count")
    before=[]
    fixed=[]
    for clue in sentences[begin:]:
        a,predicate=statement(clue,enhanced)
        if a not in ids:
            raise ValueError("unknown_object")
        for flipped,words in ((False,FORWARD),(True,BACKWARD)):
            for p in words:
                if predicate.startswith(p+" "):
                    b=normalize(predicate[len(p)+1:],enhanced)
                    if b not in ids:raise ValueError("unknown_object")
                    before.append((ids[b],ids[a]) if flipped else (ids[a],ids[b]))
                    break
            else:
                continue
            break
        else:
            fixed.append((ids[a],position(predicate,n,enhanced>=2)))
    return before,fixed,pos


def predict(text,n,enhanced=False):
    before,at,options=parse(text,n,enhanced)
    ways,ranks,_=order(n,before,at)
    okay=[label for label,entity,p in options if ranks[entity]=={p}]
    if ways==0:raise ValueError("contradictory_parse")
    possible=[label for label,entity,p in options if p in ranks[entity]]
    if len(okay)!=1 or len(possible)!=1:
        raise ValueError("not_entailed")
    return "("+okay[0]+")",ways


def audit(folder):
    t=time.process_time()
    report={}
    for name,n in zip(NAMES,(3,5,7),strict=True):
        raw=(folder/f"logical_deduction_{name}_objects.json").read_bytes()
        if len(raw)>220_000:raise ValueError("file_bound")
        tasks=json.loads(raw)["examples"]
        if not isinstance(tasks,list) or len(tasks)>300:raise ValueError("rows")
        c=Counter(total=len(tasks))
        for row in tasks:
            q=row["input"]
            try:
                got,ways=predict(q,n)
                c["right" if got==row["target"] else "wrong"]+=1
                c["right_or_wrong_from_unique_order"]+=int(ways==1)
            except ValueError as e:
                c["refused"]+=1
                c["reason_"+str(e)]+=1
        report[name]={"counts":c,"sha256":hashlib.sha256(raw).hexdigest()}
    return {"panels":report,"cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.folder),sort_keys=True,indent=2)+"\n")
