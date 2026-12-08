"""Find original role-change candidates without leaking evaluation Wikipedia pages."""
import argparse
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time
from urllib.parse import unquote,urlsplit

from audit_tabfact_manual_roles import FILES,PAIRS,REV,normalize


EXTRA={"all_positive_negative_pairs.json":"a50c5532c43fe126946c595e745d3c60ee506fc8bc02ebf604e9a884c6b2cf84",
       "table_to_page.json":"3a33bbc87b87939cbf6a86761a8920bdd55dc1ffa0a26b4dc6088c5542a47f41"}
OPS={x for p in PAIRS for x in p}|{"number","least","total","average","exactly","equal","times","twice"}
FNAME=re.compile(r"[12]-[0-9]+-[0-9]+\.html\.csv")


def canonical_url(info):
    if not info or not isinstance(info,list) or len(info)!=2:return None
    z=urlsplit(info[1])
    if z.hostname not in ("en.wikipedia.org","en.m.wikipedia.org") or not z.path.startswith("/wiki/"):
        return None
    return unquote(z.path).casefold().replace("_"," ").strip()


def changes(a,b):
    diff=[]
    for action,k,i,l,j in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if action=="equal":continue
        if action!="replace" or not 1<=i-k<=5 or not 1<=j-l<=5:
            return None
        diff.append((a[k:i],b[l:j]))
    return diff[0] if len(diff)==1 else None


def classification(a,b):
    if max(len(a),len(b))>46 or min(len(a),len(b))<8 or not ((set(a)|set(b))&OPS or any(v[0].isdigit() for v in a)):
        return None
    d=changes(a,b)
    if d is None:return None
    x,y=d
    if len(x)==len(y)==1 and ((x[0],y[0]) in PAIRS or (y[0],x[0]) in PAIRS):
        return "comparator",x,y
    if any(t[0].isdigit() for t in (*x,*y)) or any(t in OPS for t in (*x,*y)):
        return None
    return "word_span",x,y


def run(a):
    t,cpu=perf_counter(),process_time()
    pins={**{k:v for k,v in FILES.items() if k!="bootstrap.json"},**EXTRA}
    d={}
    for path,digest in pins.items():
        data=(a.source/path).read_bytes()
        if sha256(data).hexdigest()!=digest:raise ValueError("source hash differs")
        d[path]=json.loads(data)
    pair=d["all_positive_negative_pairs.json"]
    pages=d["table_to_page.json"]
    train=d["train_examples.json"]
    external=set(d["val_examples.json"])|set(d["test_examples.json"])
    outside={canonical_url(pages.get(t)) for t in external}-{None}
    occurrence=defaultdict(set)
    for tab,yes,no in pair:
        occurrence[(tab,normalize(yes))].add(1)
        occurrence[(tab,normalize(no))].add(0)
    seen=set()
    out=Counter()
    picks=[]
    counts_by_page=defaultdict(set)
    for i,(tab,yes,no) in enumerate(pair):
        out["original_pairs"]+=1
        if tab not in train or tab in external:
            out["not_exclusive_train"]+=1;continue
        page=canonical_url(pages.get(tab))
        if not page:out["missing_page"]+=1;continue
        if page in outside:out["same_article_as_held"]+=1;continue
        y,n=normalize(yes),normalize(no)
        if y==n or occurrence[(tab,y)]!={1} or occurrence[(tab,n)]!={0}:
            out["conflicting_or_identical"]+=1;continue
        key=(page,y,n)
        if key in seen:
            out["duplicate"]+=1;continue
        seen.add(key)
        out["eligible_table_provenance"]+=1
        if not FNAME.fullmatch(tab):raise ValueError("invalid original table id")
        t0=classification(y,n)
        if t0 is None:
            out["no_closed_single_change"]+=1;continue
        kind,left,right=t0
        out[f"candidate_{kind}"]+=1;counts_by_page[kind].add(page)
        picks.append(dict(row=i,table=tab,page=page,kind=kind,positive=yes,negative=no,change=[left,right]))
    picks.sort(key=lambda q:(q["kind"]!="comparator",sha256(f'tabfact-role-closure:{q["row"]}'.encode()).digest()))
    used=set();sample=[]
    for r in picks:
        if len(sample)>=20:break
        if r["page"] in used:continue
        used.add(r["page"]);sample.append(dict(id=f't{len(sample):02}',**r))
    raw=json.dumps(sample,indent=2,ensure_ascii=False).encode()+b"\n"
    if a.private.exists() and a.private.read_bytes()!=raw:raise FileExistsError("already frozen different role candidates")
    if not a.private.exists():
        part=a.private.with_suffix(".tmp");part.write_bytes(raw);part.replace(a.private)
    return dict(revision=REV,pins=pins,counts=out,page_counts={k:len(v) for k,v in counts_by_page.items()},
            sample=len(sample),sample_by_kind=Counter(r["kind"] for r in sample),packet_sha256=sha256(raw).hexdigest(),
            scope="official paired claims, strict table/page first screen; no trusted claim-to-program alignment or correctness claimed",
            wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","private"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
