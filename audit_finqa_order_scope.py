"""Audit clearly grounded two-cell, one-op comparisons in author FinQA splits."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
from unicodedata import normalize

from screen_finqa_text_roles import HASH, N, REV, rows, source

ONE=re.compile(r"greater\(([^,()]+),\s*([^,()]+)\)")
NUM=re.compile(r"(?P<usd>\$)?\s*(?P<n>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<pct>%|percent)?",re.I)
CUE=re.compile(r"\b(?:more than|less than|fewer than|higher than|lower than|greater than|smaller than|larger than|exceed(?:s|ed)?|outperform(?:s|ed)?)\b",re.I)
LT={"less than","fewer than","lower than","smaller than"}


def phrase(v):
    return " ".join(re.findall(r"[a-z0-9]+",normalize("NFKC",str(v)).casefold()))


def number(v):
    m=NUM.fullmatch(str(v).strip())
    if not m or m["usd"] and m["pct"]:
        return None
    val=Decimal(m["n"].replace(",",""))
    unit="usd" if m["usd"] else "percent" if m["pct"] else "bare"
    return (val/100 if unit=="percent" else val,unit)


def contains(q,p):
    k=phrase(p)
    return len(k)>=3 and f" {k} " in f" {q} "


def candidate(row):
    qa=row["qa"]; prog=qa["program"].strip()
    m=ONE.fullmatch(prog)
    if not m:return "not_single_greater",None
    vals=[number(v) for v in m.groups()]
    want=str(qa["exe_ans"]).strip().casefold()
    if None in vals or vals[0][0]==vals[1][0] or want!=("yes" if vals[0][0]>vals[1][0] else "no"):
        return "invalid_literal_or_yes_no",None
    gold=qa["gold_inds"]
    if not gold or any(not re.fullmatch(r"table_\d+",k) for k in gold):
        return "not_table_only",None
    table=row["table"]
    if not table or not table[0] or any(len(x)!=len(table[0]) for x in table):
        return "malformed_table",None
    # Scan the entire table data area, not only the annotator's evidence rows.
    locations={v[0]:[] for v in vals}
    for i,r in enumerate(table[1:],1):
        for j,s in enumerate(r[1:],1):
            parsed=number(s)
            if parsed is not None and parsed[0] in locations:
                locations[parsed[0]].append((i,j,parsed[1]))
    where=[locations[v[0]] for v in vals]
    if any(len(p)!=1 for p in where):return "not_unique_numeric_cells",None
    (a,b,u),(c,d,v)=(p[0] for p in where)
    if u!=v or any(vals[i][1]!="bare" and vals[i][1]!=s for i,s in enumerate((u,v))):
        return "different_units",None
    if {int(k[6:]) for k in gold}!={a,c}:return "gold_rows_not_exact",None
    if (a==c)==(b==d):return "not_one_common_axis",None
    q=phrase(qa["question"])
    cues=CUE.findall(q)
    if len(cues)!=1:return "not_one_direction_phrase",None
    if a==c:
        unique_names=(table[0][b],table[0][d])
        key=table[a][0]
    else:
        unique_names=(table[a][0],table[c][0])
        key=table[0][b]
    # Every explicit entity and common metric/time title must occur verbatim
    # after punctuation normalization; this is conservative, not semantic proof.
    if len({phrase(k) for k in (*unique_names,key)})!=3 or not all(contains(q,k) for k in (*unique_names,key)):
        return "missing_explicit_name_or_axis",None
    return "machine_candidate",("LT" if cues[0] in LT else "GT",want)


def run(root):
    data={k:rows(root,k) for k in N}; doc={k:{source(x) for x in v}-{None} for k,v in data.items()}
    pages={k:{x["id"].rsplit("-",1)[0] for x in v if source(x)} for k,v in data.items()}
    summary={}
    for name, examples in data.items():
        counts=Counter();groups=Counter();eligible=set()
        for ex in examples:
            reason,label=candidate(ex)
            counts[reason]+=1
            if label:
                groups[":".join(label)]+=1
                eligible.add(source(ex))
        summary[name]=dict(total=len(examples),counts=counts,machine_candidate_groups=groups,
                           candidate_issuer_year_groups=len(eligible-{None}))
    return dict(revision=REV,source_hashes=HASH,counts=summary,fit_performed=False,
                issuer_year_proxy_overlap_between_splits={f"{a}:{b}":len(doc[a]&doc[b])
                for a,b in (("train","dev"),("train","test"),("dev","test"))},
                exact_source_page_key_overlap_between_splits={f"{a}:{b}":len(pages[a]&pages[b])
                for a,b in (("train","dev"),("train","test"),("dev","test"))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.source),indent=2,sort_keys=True))
