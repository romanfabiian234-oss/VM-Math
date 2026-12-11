"""TimeQA Dev source audit: exact month witnesses, page-level counting, no fitting."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import re
from pathlib import Path

SHA="7d851056974c2af85abc2167a4416a8b376a3f4e84541af488b6197edd76a4f7"
MONTHS=("January February March April May June July August September October November December").split()
M={v.lower()[:3]: i for i,v in enumerate(MONTHS,1)}
DATE=r"([a-zA-Z]{3,9})\s+(\d{4})"
RANGES={
    "from_to":re.compile(r"\bfrom\s+"+DATE+r"\s+(?:to|until|through)\s+"+DATE+r"\b",re.I),
    "between_and":re.compile(r"\bbetween\s+"+DATE+r"\s+and\s+"+DATE+r"\b",re.I),
}
def month(s):
    m=re.fullmatch(DATE,s.strip())
    if not m: return None
    word=m[1].lower()
    number=M.get(word[:3])
    if number is None or word not in (MONTHS[number-1].lower(),MONTHS[number-1][:3].lower()):
        return None
    return 12*int(m[2])+number-1

def same_sentence(para, lo, hi):
    return not re.search(r'[;?!]|\s\.\s|\.\s+[A-Z]',para[lo:hi])

def matches(para, start, end, answer, target):
    if not (0 <= start < end <= len(para) and para[start:end].strip()==answer.strip()):
        return ()
    results=[]
    lo,hi=max(0,start-120),min(len(para),end+120)
    for form,rx in RANGES.items():
        for m in rx.finditer(para,lo,hi):
            dates=(month(m[1]+" "+m[2]),month(m[3]+" "+m[4]))
            if dates==target and same_sentence(para,min(start,m.start()),max(end,m.end())):
                results.append(form)
    return tuple(results)

def analyze(path):
    blob=Path(path).read_bytes()
    sha=hashlib.sha256(blob).hexdigest()
    if sha!=SHA: raise ValueError("unexpected source")
    rows=json.loads(blob)
    c=Counter(); admitted=defaultdict(set); forms=Counter(); relations=Counter()
    pair_pages=set(); pair_count=0
    all_roots={r["link"] for r in rows}
    for r in rows:
        terms=set()
        for dates,spans in r["questions"]:
            c["windows"]+=1
            target=tuple(month(s) for s in dates)
            if any(d is None for d in target) or target[0]>=target[1]: continue
            c["ordered_nondegenerate_exact_month_windows"]+=1
            for s in spans:
                txt=s["answer"].strip()
                if not txt: continue
                c["nonempty_annotated_spans"]+=1
                p=r["paras"][s["para"]]
                if p[s["from"]:s["end"]].strip()==txt: c["exact_span_offsets"]+=1
                f=matches(p,s["from"],s["end"],txt,target)
                if len(f)!=1: continue
                c["literal_same_sentence_candidates"]+=1
                forms[f[0]]+=1
                relations[r["type"]]+=1
                terms.add((target,txt.casefold()))
                admitted[r["link"]].add(target)
        for (a,x),(b,y) in combinations(terms,2):
            if x!=y and (a[1]<b[0] or b[1]<a[0]) and (a[1]-a[0] != b[1]-b[0]):
                pair_count+=1
                pair_pages.add(r["link"])
    counts=dict(c,rows=len(rows),source_pages=len(all_roots),containment_pages=len(admitted),
                comparison_pages=len(pair_pages),comparison_candidates=pair_count)
    route="manual_review" if min(len(admitted),len(pair_pages))>=8 and len(forms)>=2 else "source_shortfall"
    return {"counts":counts,"forms":forms,"relations":relations,"route":route,"source_sha256":sha}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,choices=[1],default=1)
    parser.add_argument("--source",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--receipt")
    args=parser.parse_args()
    if args.receipt:
        r=json.loads(Path(args.receipt).read_text())
        if r["route"] not in ("manual_review","source_shortfall"): raise ValueError("bad receipt route")
        result={"route":"no_fit","counts":r["counts"],"next":
                "blind independent witness review only" if r["route"]=="manual_review" else
                "find a source that annotates paired semantic intervals, not merely query windows"}
    else:
        result=analyze(args.source)
    with open(args.out,"x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True)
if __name__=="__main__":
    main()
