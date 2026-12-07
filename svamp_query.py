"""One-shot arithmetic word-problem benchmark; stateless question-aware program ranking."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib
from itertools import permutations
import json
from pathlib import Path
import re
import resource
import time

from mathqa_verified import PROBLEM_NUM, numbers

TOK = re.compile("[a-z]+")
STOP = set("how many much did does is are was were the a in on of for does he she they their her his it each has have by total now left remaining more than fewer less what number some after before there all together to with same as difference rest and had if per an from can could would that".split())
BODY = {
 "add":(r"\b(?:bought|received|earned|found|collected|added|arrived|combined|another|joined|also)\b",),
 "sub":(r"\b(?:gave|lost|spent|used|left|sold|ate|removed|threw|less|took|paid|remaining|fewer|rest)\b",),
 "mul":(r"\b(?:each|every|per|groups of|boxes of|packs of|twice|times)\b",),
 "div":(r"\b(?:shared|divided|equally|split|distributed|each get)\b",),
}
QUERY = {
 "add":(r"\b(?:in total|altogether|together|in all|combined|sum)\b",),
 "diff":(r"\b(?:how many more|how much more|how many fewer|how many less|difference|how much less)\b",),
 "sub":(r"\b(?:left|remain(?:ing|s)?|rest|extra|still)\b",),
 "mul":(r"\b(?:in all|in total|altogether|together)\b",),
 "div":(r"\b(?:how many (?:groups|packs|boxes|bags)|each (?:get|receive)|per (?:person|box|bag))\b",),
}
JOIN = re.compile(r"\b(?:after|and|but|then|while)\b")


@dataclass(frozen=True)
class Program:
    op: str
    args: tuple[int,...]

    def evaluate(self, ns):
        v=[ns[i] for i in self.args]
        if self.op == "add":
            return sum(v,Q(0))
        if self.op == "sub":
            return v[0]-sum(v[1:],Q(0))
        if self.op == "diff":
            return abs(v[0]-v[1])
        if self.op == "mul":
            return v[0]*v[1]
        if self.op == "div":
            return v[0]/v[1]
        raise ValueError("unknown operation")


def candidates(n):
    for i,j in permutations(range(n),2):
        if i<j:
            for op in ("add","mul","diff"):
                yield Program(op,(i,j))
        for op in ("sub","div"):
            yield Program(op,(i,j))
    if n>=3:
        for i,j,k in permutations(range(n),3):
            if i<j<k:
                yield Program("add",(i,j,k))
            if j<k:
                yield Program("sub",(i,j,k))


def stems(s):
    return {w[:-1] if len(w)>3 and w.endswith("s") else w for w in TOK.findall(s) if w not in STOP}


def scopes(body):
    contexts=[]
    for m in PROBLEM_NUM.finditer(body):
        before=JOIN.split(body[max(0,m.start()-60):m.start()])[-1]
        after=JOIN.split(body[m.end():m.end()+35])[0]
        contexts.append(stems(before)|stems(after))
    return contexts


def prior(body, question, ns, contexts, p):
    bs={op:int(any(re.search(rx,body) for rx in rs)) for op,rs in BODY.items()}
    qs={op:int(any(re.search(rx,question) for rx in rs)) for op,rs in QUERY.items()}
    score={"add":1+3*bs["add"],"sub":3*bs["sub"],"diff":0,
           "mul":3*bs["mul"]-1,"div":5*bs["div"]-2}[p.op]
    score+= {"add":3*qs["add"],"sub":4*qs["sub"],"diff":8*qs["diff"],
             "mul":5*qs["mul"]*bs["mul"],"div":6*qs["div"]}[p.op]
    if p.op in ("add","mul","div") and qs["diff"]:
        score-=4
    if p.op=="sub" and qs["add"]:
        score-=3
    if p.op=="mul" and qs["sub"]:
        score-=2
    s=stems(question)
    if s:
        score+=sum(min(2,len(s & contexts[i])) for i in p.args)
    if len(p.args)==3:
        score-=4
    if p.op in ("sub","div") and p.args[0]>p.args[1]:
        score-=1
    return score


def pick(body, question):
    if not isinstance(body,str) or not isinstance(question,str) or len(body)+len(question)>1800:
        return None
    body,question=re.sub(r"(?<=\d)\.(?!\d)", " ", body.lower()),question.lower()
    ns=numbers(body)
    if not 2<=len(ns)<=5:
        return None
    contexts=scopes(body)
    best=None
    for p in candidates(len(ns)):
        try:
            a=p.evaluate(ns)
        except ZeroDivisionError:
            continue
        if a<0 or a>10**15:
            continue
        key=prior(body,question,ns,contexts,p),-sum(p.args),-len(p.args)
        if best is None or key>best[0]:
            best=key,a
    return None if best is None else best[1]


def chronological(body,question):
    ns=numbers(re.sub(r"(?<=\d)\.(?!\d)", " ", body))
    if not 2<=len(ns)<=5:
        return None
    return ns[0]+ns[1]


def audit(raw, pinned):
    started=time.process_time()
    if len(raw)>800_000 or hashlib.sha256(raw).hexdigest()!=pinned:
        raise ValueError("unverified snapshot")
    rows=json.loads(raw,parse_float=Q)
    if not isinstance(rows,list) or not 1<=len(rows)<=1500:
        raise ValueError("unexpected row count")
    methods={
        "query_program":pick,
        "body_ablation":lambda b,q:pick(b,""),
        "first_pair_add":chronological,
    }
    scores={x:Counter() for x in methods}
    by_type={}
    paired=Counter()
    query_changed=0
    for row in rows:
        body,question=row["Body"],row["Question"]
        if not isinstance(body,str) or not isinstance(question,str) or len(body)+len(question)>1800:
            raise ValueError("unexpected input size")
        # Predictions use only body and question; answers and type are read afterward.
        outputs={name:fn(body,question) for name,fn in methods.items()}
        gold=Q(row["Answer"])
        kind=str(row["Type"])[:48]
        group=by_type.setdefault(kind,{x:Counter() for x in methods})
        outcomes={}
        for k,v in outputs.items():
            tag="abstained" if v is None else "right" if v==gold else "wrong"
            outcomes[k]=tag
            scores[k][tag]+=1
            group[k][tag]+=1
        query_changed+=int(outputs["body_ablation"]!=outputs["query_program"])
        paired[outcomes["body_ablation"]+"->"+outcomes["query_program"]]+=1
    return {"n":len(rows),"source_sha256":pinned,"metrics":scores,"by_type":by_type,
            "body_to_query":paired,"query_changed_answer":query_changed,
            "cpu_s":time.process_time()-started,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.dataset.read_bytes(),a.sha256),sort_keys=True,indent=2)+"\n")
