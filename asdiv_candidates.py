"""Candidate-space audit on an external elementary word-problem dataset."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import time
from xml.etree import ElementTree as ET

from svamp_query import pick
from expression_eval import Unsupported,execute,parse

NUM=re.compile(r"(?<![\w.])[-+]?(?:\d{1,9}(?:,\d{3})*(?:\.\d{1,8})?|\.\d{1,8})(?:/\d{1,8}|%)?(?!\w)")
ANSWER=re.compile(r"\s*([-+]?(?:\d{1,9}(?:,\d{3})*(?:\.\d{1,8})?|\.\d{1,8})(?:/\d{1,8}|%)?)(?:\s*\([^()]+\))?\s*")
UNITS=(("money",r"(?:dollars?|cents?|pesos?|coins?|euros?)"),("distance",r"(?:miles?|meters?|kilometers?|feet|foot|inches?)"),
       ("time",r"(?:seconds?|minutes?|hours?|days?|weeks?)"),("mass",r"(?:grams?|kilograms?|pounds?|ounces?)"),
       ("volume",r"(?:liters?|gallons?|cups?)"))
BASE=("money","distance","time","mass","volume")
ZERO=(0,)*len(BASE)
ORDER={"+":0,"-":1,"*":2,"/":3}


@dataclass(frozen=True)
class Expr:
    value:Q
    dim:tuple|None
    refs:int


def number(s):
    v=Q(s.rstrip("%").replace(",",""))
    return v/100 if s.endswith("%") else v


def unit(s):
    for i,(_,pattern) in enumerate(UNITS):
        if re.match(r"\s*"+pattern+r"\b",s,re.I):
            return tuple(int(x==i) for x in range(len(BASE)))
    return None


def literals(body,question):
    text=body+" "+question
    out=[]
    for m in NUM.finditer(text):
        val=number(m[0])
        left=text[m.start()-1:m.start()] if m.start()>0 else ""
        dim=ZERO if m[0].endswith("%") else ((1,0,0,0,0) if left=="$" else unit(text[m.end():]))
        out.append(Expr(val,dim,1<<len(out)))
    return out


def apply(a,b,op,typed):
    d=None
    if typed and a.dim is not None and b.dim is not None:
        if op in "+-":
            if a.dim!=b.dim:return None
            d=a.dim
        else:
            d=tuple(x+(y if op=="*" else -y) for x,y in zip(a.dim,b.dim,strict=True))
    if op=="+":v=a.value+b.value
    elif op=="-":v=a.value-b.value
    elif op=="*":v=a.value*b.value
    elif b.value:v=a.value/b.value
    else:return None
    if v<0 or abs(v)>10**12 or v.denominator>10**8:return None
    return Expr(v,d,a.refs|b.refs)


def choices(e,depth,typed):
    out=set()
    first=set()
    for i,a in enumerate(e):
        for j,b in enumerate(e):
            if i==j:continue
            for op in ORDER:
                if op in "+*" and i>j:continue
                p=apply(a,b,op,typed)
                if p is not None:first.add(p)
    out|=first
    if depth==2:
        for a in first:
            for b in e:
                if a.refs & b.refs:continue
                for op in ORDER:
                    p=apply(a,b,op,typed)
                    if p is not None:out.add(p)
                    if op in "-/":
                        p=apply(b,a,op,typed)
                        if p is not None:out.add(p)
    return out


def read(path,digest):
    raw=path.read_bytes()
    if len(raw)>1_200_000 or hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("unverified input")
    if re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b",raw,re.I):
        raise ValueError("unexpected XML declarations")
    root=ET.fromstring(raw)
    for item in root.iter("Problem"):
        yield tuple(item.findtext(k) or "" for k in ("Body","Question","Answer","Formula"))


def audit(path,digest):
    t=time.process_time()
    counts=Counter()
    categories={k:Counter() for k in ("one_step","two_step","unit_filter")}
    false_hit_chance={k:0. for k in categories}
    for body,q,a,f in read(path,digest):
        counts["raw"]+=1
        m=ANSWER.fullmatch(a)
        if m is None:
            counts["non_scalar_answer"]+=1
            continue
        try:
            expected=number(m[1])
            left,right=f.split("=",1)
            reference=execute(parse(left),Q)
            right_check=execute(parse(right),Q)
            inputs=literals(body,q)
        except (Unsupported,ArithmeticError,ValueError):
            counts["unsupported_annotation"]+=1
            continue
        if reference!=expected or right_check!=expected:
            counts["discordant_annotation"]+=1
            continue
        counts["verified"]+=1
        if len(body)+len(q)>1800 or not 2<=len(inputs)<=6:
            counts["outside_candidate_input"]+=1
            continue
        counts["eligible"]+=1
        amt=pick(body,q)
        counts["old_right" if amt==expected else "old_abstained" if amt is None else "old_wrong"]+=1
        for name,depth,typed in (("one_step",1,False),("two_step",2,False),("unit_filter",2,True)):
            values={p.value for p in choices(inputs,depth,typed)}
            c=categories[name]
            c["summed_values"]+=len(values)
            c["unique_value_rows"]+=int(len(values)==1)
            hits=expected in values
            c["gold_reachable"]+=int(hits)
            if hits:
                false_hit_chance[name]+=1/len(values)
    return {"raw_and_filters":counts,"candidate_spaces":categories,
            "random_expected_correct_rows":false_hit_chance,
            "sha256":digest,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.data,a.sha256),sort_keys=True,indent=2)+"\n")
