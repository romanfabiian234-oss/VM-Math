"""Bounded source/role audit for direct lexical links from requests to quantities."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_aggregate_width import Deny
from audit_quantity_role import load
from learned_gsm_baseline import read
from neural_trace_corpus import WORD_VALUES,mentions
from train_constant_planner import MENTIONS,prepare

WORDS=re.compile(r"[A-Za-z]+")
BOUNDARY=re.compile(r"(?<=[.!?])\s+")
CLAUSE=re.compile(r"[;,]|(?<!\d)[.!?](?!\d)|\b(?:while|whereas|but)\b",re.I)
STOP=frozenset(("a an the in it its he she him her his how many much does do did was were is are has had have "
                "of and or not at on over under by for to each their they total together with than that this "
                "what which can could will would from then now all most least if them both there "
                "number amount more less need needs").split())|set(WORD_VALUES)


def content(line):
    return [(m.start(),m.group().lower()) for m in WORDS.finditer(line)
            if len(m.group())>=3 and m.group().lower() not in STOP]


def features(line):
    """Return identifier-free features; exact copy only, one pass over text."""
    bounds=list(BOUNDARY.finditer(line.strip()))
    text=line.strip()
    found=mentions(text,words=True)
    zero=[(0,0.)]*len(found)
    if not bounds or not text.endswith("?"):return zero,""
    point=bounds[-1].end()
    query={w for _,w in content(text[point:])}
    history=text[:point]
    breaks=[0,*[i.end() for i in CLAUSE.finditer(history)],point]
    same=[(p,w) for p,w in content(history) if w in query]
    feats=[]
    for (start,_),_ in found:
        if start>=point:
            feats.append((0,0.))
            continue
        lo,hi=next((a,b) for a,b in zip(breaks,breaks[1:]) if a<=start<b)
        matches=[(p,w) for p,w in same if lo<=p<hi]
        dist=min((abs(start-p) for p,_ in matches),default=None)
        feats.append((len({w for _,w in matches}),0. if dist is None else 1/(1+dist/12)))
    return feats,history


def options(edges,trade):
    """All slots tied above the second-rank cutoff, without pretending ties resolve."""
    if trade and len(edges)>2:
        edges=edges[1:]+edges[:1]
    if len(edges)<2:return set()
    cutoff=sorted(edges)[-2]
    return {i for i,e in enumerate(edges) if e>=cutoff} if cutoff[0]>0 else set()


def score(q,action,c):
    edges,history=features(q)
    c["rows"]+=1
    if not history:return False,False
    c["isolated_question"]+=1
    o,l,r=action
    sets=tuple({i for i in side if 0<=i<min(len(edges),MENTIONS)} for side in (l,r))
    if not all(sets):
        c["outside_visible_first"]+=1
        return False,False
    c["has_physical_targets"]+=1
    strong=all(any(i<len(edges) and edges[i][0]>0 for i in s) for s in sets)
    c["both_reference_sides_with_cue"]+=strong
    outcomes=[]
    for tag,trade in (("aligned",False),("rotated",True)):
        p=options(edges,trade)
        ok=len(p)==2 and all(s&p for s in sets) and any(i!=j for i in sets[0]&p for j in sets[1]&p)
        c[tag+"_unique_two"]+=len(p)==2
        c[tag+"_unique_pair_correct"]+=ok
        outcomes.append(ok)
    return tuple(outcomes)


def run(a):
    tick,cpu=perf_counter(),process_time()
    _,_,d,ids=prepare(a.gsm,include_source_ids=True)
    q=read(a.gsm,"train")
    if set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):raise ValueError("source split overlaps")
    fit={}
    for partition in ("train","held"):
        count=Counter()
        for i,(_,_,steps) in zip(ids["enhanced"][partition],d["enhanced"][partition],strict=True):
            score(q[i]["question"],steps[0],count)
        fit[partition]=dict(count)
    roles,_=load(a.panel,Deny(()))
    panel=Counter()
    paired=[]
    for row in roles:
        o,l,r=row["plan"][0]
        paired.append(score(row["question"],(o,(l,),(r,)),panel))
    for x,y in zip(paired[::2],paired[1::2],strict=True):
        panel["aligned_both_queries"]+=x[0] and y[0]
        panel["rotated_both_queries"]+=x[1] and y[1]
    return dict(fit=fit,role_panel=panel,panel_sha256=sha256(a.panel.read_bytes()).hexdigest(),
                scope="fixed diagnostic; no weights changed; top-two cue support is not model answer accuracy",
                wall_seconds=perf_counter()-tick,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--panel",type=Path,default=Path("data/role-grounding-pairs.json"))
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
