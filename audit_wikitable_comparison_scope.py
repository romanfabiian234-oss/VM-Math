"""Read-only lexical upper bound for two-entity cases in original WikiTableQuestions TSV."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re


PAIR = re.compile(r"^(.+?)\s*(?:[,;:–—]|--+)\s*([^,;:?]{2,60}?)\s+or\s+([^,;:?]{2,60}?)\??$", re.I)
CUE = re.compile(r"\b(more|less|fewer|higher|lower|greater|smaller|larger)\b", re.I)
LOW = {"less", "fewer", "lower", "smaller"}
SOURCE = "7d455a5a707b96341ef72aff9428749d443d8aa9"


def remit(path):
    with path.open(encoding="utf-8", newline="") as handle:
        data=list(csv.DictReader(handle,delimiter="\t",quoting=csv.QUOTE_NONE))
    if not all(set(r)=={"id","utterance","context","targetValue"} for r in data):
        raise ValueError("malformed author TSV")
    all_tables={x["context"] for x in data}
    broad=Counter(); by=Counter(); strict_tables=set(); per_dir={"GT":set(),"LT":set()}
    for row in data:
        q=row["utterance"].strip()
        for c in set(m.casefold() for m in CUE.findall(q)):
            if re.search(r"\bor\b",q,re.I):
                broad[c]+=1
        m=PAIR.fullmatch(q)
        if not m:
            continue
        cues=CUE.findall(m[1])
        u,v=m[2].strip().casefold(),m[3].strip().casefold()
        if len(cues)!=1 or u==v or row["targetValue"].strip().casefold() not in {u,v}:
            continue
        cue=cues[0].casefold();by[cue]+=1
        strict_tables.add(row["context"])
        per_dir["LT" if cue in LOW else "GT"].add(row["context"])
    return dict(rows=len(data),table_count=len(all_tables),source_sha256=sha256(path.read_bytes()).hexdigest(),
                broad_or_cues=dict(broad),suffix_and_exact_answer_rows=dict(by),suffix_tables=len(strict_tables),
                suffix_tables_by_direction={k:len(v) for k,v in per_dir.items()}),all_tables


def run(train, test):
    tr,tr_tables=remit(train)
    te,te_tables=remit(test)
    return dict(source_commit=SOURCE,training=tr,pristine_unseen_tables=te,
                exact_table_path_overlap=len(tr_tables&te_tables),actual_role_counts=None,
                independent_role_review=False,fit_performed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path);p.add_argument("test",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.training,a.test),indent=2,sort_keys=True))
