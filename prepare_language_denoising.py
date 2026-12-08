"""Seal question-only, attribution-preserving text for a future language pilot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter
from zipfile import ZipFile

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import previous
from audit_mathqa_corpus import PIN
from learned_gsm_baseline import read,tokens
from train_constant_planner import prepare


P=881601
SCOPE=re.compile(r"^[a-zA-Z0-9 .?',:;%$-]+$")
CATS={"general","gain","physics","other","geometry","probability"}


def candidates(data):
    """Expose questions and provenance only, never Rationales/answers/options."""
    for i,r in enumerate(data):
        q=r["Problem"].strip()
        category=r["category"]
        if not 14<=len(tokens(q))<=105 or not q.endswith("?") or not SCOPE.fullmatch(q):
            continue
        if category not in CATS or re.search(r"\b(?:option|options|following|figure|above)\b",q,re.I):
            continue
        if re.search(r"(?:\.\s*\.\s*\.|\b(?:rs\s*\.\s*rs)\b)",q,re.I):
            continue
        yield i,category,q


def run(a):
    t0=perf_counter()
    h=sha256(a.archive.read_bytes()).hexdigest()
    if h!=PIN: raise ValueError("unverified source")
    with ZipFile(a.archive) as z:
        train=z.getinfo("train.json")
        if train.file_size>25_000_000: raise ValueError("train split too large")
        corpus=json.loads(z.read(train))
    if len(corpus)!=29837: raise ValueError("wrong source split")
    other=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    for path in a.independent_panels:
        if not path.is_file(): raise FileNotFoundError(path)
        rows=json.loads(path.read_text())
        for r in rows:
            if "story" in r:
                for q,*_ in r["variants"]: other.add(key(r["story"]+" "+q))
            else: other.add(key(r["question"]))
    deny_n=len(other.exact)
    eligible=list(candidates(corpus))
    order=list(range(len(eligible)))
    random.Random(P).shuffle(order)
    bins=Counter()
    decisions=Counter()
    ext=[]
    for j in order:
        i,cat,q=eligible[j]
        k=key(q)
        blocked=other.reason(k)
        if blocked:
            decisions[blocked]+=1
            continue
        if len(ext)==a.limit: break
        if bins[cat]>=a.limit//2:
            decisions["category_cap"]+=1
            continue
        other.add(k);bins[cat]+=1
        ext.append({"source_id":i,"category":cat,"question":q})
    _,_,_,ids=prepare(a.gsm,include_source_ids=True)
    source=read(a.gsm,"train")
    ind=set(ids["enhanced"]["held"])|set(ids["word"]["held"])|set(ids["literal"]["held"])
    classes=ids["enhanced"]["train"]
    if ind.intersection(classes): raise ValueError("unexpected structural split conflict")
    fit=[{"source_id":i,"question":source[i]["question"]} for i in classes]
    blob=json.dumps({"gsm_fit":fit,"mathqa_train_questions":ext},sort_keys=True,separators=(",",":")).encode()
    if a.private_out is not None:
        tmp=a.private_out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(a.private_out)
    n1=sum(len(tokens(r["question"])) for r in fit)
    n2=sum(len(tokens(r["question"])) for r in ext)
    return dict(mathqa_archive_sha256=h,sample_seed=P,requested_external_limit=a.limit,raw_eligible=len(eligible),
                prior_deny_keys=deny_n,gsm_fit_rows=len(fit),external_questions=len(ext),categories=bins,decisions=decisions,
                gsm_fit_tokens=n1,external_tokens=n2,manifest_sha256=sha256(blob).hexdigest(),
                independent_panel_hashes={x.name:sha256(x.read_bytes()).hexdigest() for x in a.independent_panels},
                wall_seconds=perf_counter()-t0,validation="question-only; sample-level lexical filters, not a mathematical annotation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","archive"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    p.add_argument("--independent-panels",nargs="+",type=Path,required=True)
    p.add_argument("--limit",type=int,default=8000)
    p.add_argument("--private-out",type=Path)
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    if not 400<=a.limit<=8000: p.error("bounded corpus limits only")
    print(json.dumps(run(a),indent=2,allow_nan=False))
