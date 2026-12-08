"""Freeze a DROP TRAIN-only candidate manifest; gold numbers are an offline filter."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time
from urllib.parse import unquote,urlsplit
from zipfile import ZipFile

from learned_gsm_baseline import tokens
from learned_trace_planner import WORDS
from neural_trace_corpus import mentions

SOURCE_SHA="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
PREFIX="drop_dataset/"
NORM=re.compile(r"[a-z]+|#")


def sha(data):
    return sha256(data).hexdigest()


def jbytes(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()


def article(url):
    o=urlsplit(url or "")
    leaf=unquote(o.path).strip("/").removeprefix("wiki/").replace("_"," ")
    return " ".join(leaf.casefold().split()) if o.hostname in {"en.wikipedia.org","en.m.wikipedia.org"} else ""


def normalized(text):
    return tuple(NORM.findall(re.sub(r"\d[\d,.]*","#",text.casefold())))


def math_pairs(values,target):
    found=set()
    for i,j in combinations(range(len(values)),2):
        a,b=values[i],values[j]
        for op,x,y,result in (("add",i,j,a+b),("mul",i,j,a*b),("sub",i,j,a-b),("sub",j,i,b-a)):
            if result==target:found.add((op,x,y))
        if b and a/b==target:found.add(("div",i,j))
        if a and b/a==target:found.add(("div",j,i))
    return found


def screen(data,dev_article,dev_id,dev_passage):
    count=Counter()
    sites=set()
    cands=[]
    for key,row in data.items():
        count["train_passages"]+=1
        wiki=article(row.get("wiki_url"))
        story=row["passage"]
        if not wiki:
            count["unknown_article"]+=1
            continue
        if wiki in dev_article or key in dev_id or normalized(story) in dev_passage:
            count["drop_dev_source_collision"]+=1
            continue
        spans=mentions(story,words=True)
        if not 4<=len(spans)<=8 or len(tokens(story))>=WORDS-12:
            count["outside_model_budget"]+=1
            continue
        vals=[v for _,v in spans]
        for qa in row["qa_pairs"]:
            count["examined_questions"]+=1
            answer=qa["answer"]
            q=qa["question"]
            if not answer.get("number") or any(answer.get("date",{}).values()) or answer.get("spans"):
                continue
            if 1+len(tokens(story+" "+q))>WORDS or len(mentions(q,words=True))>2:
                continue
            raw=answer["number"].replace(",","")
            if len(raw)>24 or not re.fullmatch(r"-?\d+(?:\.\d+)?",raw):continue
            y=Fraction(raw)
            if y in vals or abs(y)>100_000:continue
            m=math_pairs(vals,y)
            if len(m)!=1:continue
            op,x,z=m.pop()
            count["candidate_"+op]+=1
            sites.add(wiki)
            cands.append(dict(passage_id=key,article=wiki,question_id=qa["query_id"],
                              question=q,passage=story,target=str(y),op=op,
                              pointer_spans=[list(spans[x][0]),list(spans[z][0])]))
    return cands,count,len(sites)


def diverse(candidates,size):
    """One example per article, with round-robin operations where available."""
    by={op:[] for op in ("add","sub","mul","div")}
    for row in candidates:
        by[row["op"]].append((sha(row["question_id"].encode()),row))
    for rows in by.values():rows.sort(reverse=True,key=lambda x:x[0])
    articles=set();out=[];ops=Counter()
    while len(out)<size and any(by.values()):
        for kind in by:
            rows=by[kind]
            while rows and rows[-1][1]["article"] in articles:rows.pop()
            if rows and len(out)<size:
                _,row=rows.pop();articles.add(row["article"]);out.append(row);ops[kind]+=1
    return out,ops


def main(a):
    w,c=perf_counter(),process_time()
    dg=sha(a.archive.read_bytes())
    if dg!=SOURCE_SHA:raise ValueError("unexpected DROP revision")
    with ZipFile(a.archive) as z:
        dev=json.load(z.open(PREFIX+"drop_dataset_dev.json"))
        fit=json.load(z.open(PREFIX+"drop_dataset_train.json"))
        license_text=z.read(PREFIX+"license.txt")
    if b"CC BY-SA 4.0" not in license_text:raise ValueError("unknown dataset license")
    dev_article={article(i.get("wiki_url")) for i in dev.values()}-{""}
    dnorm={normalized(i["passage"]) for i in dev.values()}
    candidates,counts,sites=screen(fit,dev_article,set(dev),dnorm)
    pick,by=diverse(candidates,a.sample)
    packet=jbytes(pick)
    if a.private.exists():
        if a.private.read_bytes()!=packet:raise FileExistsError("sealed private DROP packet differs")
    else:
        tmp=a.private.with_suffix(".tmp");tmp.write_bytes(packet);tmp.replace(a.private)
    return dict(archive_sha256=dg,license_sha256=sha(license_text),source_license="CC BY-SA 4.0",
                dev_passages=len(dev),dev_known_articles=len(dev_article),counts=counts,
                distinct_fit_candidate_articles=sites,sample=len(pick),sample_by_operation=by,
                sealed_packet_sha256=sha(packet),sample_article_disjoint=True,
                status="SCREEN_ONLY_NOT_TRAIN_READY",
                remaining_gates=["near duplicate and external comparison", "two blinded semantic reviews", "verified role strata"],
                wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("archive","private"):p.add_argument("--"+field,required=True,type=Path)
    p.add_argument("--sample",type=int,default=40)
    p.add_argument("--threads",type=int,default=1)  # queue budget; screen is single threaded
    a=p.parse_args()
    if not 1<=a.sample<=40:p.error("bounded diagnostic only")
    print(json.dumps(main(a),indent=2,allow_nan=False))
