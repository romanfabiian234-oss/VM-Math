"""Check provenance and whether TabFact exposes paired manual comparison traces."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time


REV="2ab782ba42b5808076ac91fec846473aa5315a79"
FILES={
 "bootstrap.json":"4d3d459de07b8e4d85a9b6febb4624c88dfbf5d3062802ba790b60ca5f2058ff",
 "train_examples.json":"6526a02bbec3192ac224d0257cd1f70225943f4c2be4b14587c236372caa27a1",
 "val_examples.json":"a01c1b3fee6eab8138bc91bcb2f7a35f13b4c04c83f3b2dc37c17f501374f74e",
 "test_examples.json":"28cdc15c36d6126bba96eaaac735ed45c3e9747a49acab6d012b5d39b6bd648e"}
TOKEN=re.compile(r"[a-z]+|\d+(?:[.,]\d+)*|[^\w\s]")
SCAN=re.compile(r"(\w+)\{")
PAIRS=(("greater","less"),("higher","lower"),("older","younger"),("earlier","later"),("first","last"),
       ("longer","shorter"),("more","fewer"),("more","less"),("largest","smallest"),("most","least"),
       ("before","after"),("highest","lowest"),("many","few"))
STUDY={"greater","less","less_eq","greater_eq","eq","not_eq","round_eq"}


def normalize(s):
    if not isinstance(s,str):raise ValueError("claim must be a string")
    return tuple(TOKEN.findall(s.casefold()))


def alternates(words):
    opposite=defaultdict(set)
    for a,b in PAIRS:opposite[a].add(b);opposite[b].add(a)
    for i,v in enumerate(words):
        for z in sorted(opposite[v]):
            yield words[:i]+(z,)+words[i+1:],f"{v}/{z}"


def exact_labels(examples):
    labels=defaultdict(set)
    if not isinstance(examples,list) or len(examples)!=3:raise ValueError("changed release schema")
    for text,val in zip(*examples[:2],strict=True):
        if type(val) is not int or val not in (0,1):raise ValueError("changed label ontology")
        labels[normalize(text)].add(val)
    return labels


def run(a):
    t,cpu=perf_counter(),process_time()
    data={}
    for file,digest in FILES.items():
        raw=(a.source/file).read_bytes()
        if sha256(raw).hexdigest()!=digest:raise ValueError("wrong published source")
        data[file]=json.loads(raw)
    train=data["train_examples.json"]
    val=data["val_examples.json"];test=data["test_examples.json"]
    if len(train)!=13182 or len(val)!=1696 or len(test)!=1695:raise ValueError("changed table split")
    shared=(set(val)|set(test))&set(train)
    boot=data["bootstrap.json"]
    counts=Counter();families=Counter();match=[];table_count=0
    for table,rows in boot.items():
        in_train=table in train and table not in shared
        if in_train:table_count+=1
        by=exact_labels(train[table]) if in_train else {}
        for row in rows:
            if not isinstance(row,list) or len(row)!=5:raise ValueError("changed annotation schema")
            counts["manual"]+=1
            text,_,_,_,expr=row
            v=expr.rsplit("=",1)[-1].strip()
            if v not in ("True","False"):raise ValueError("changed annotation true/false marker")
            counts["suffix_"+v]+=1
            if not in_train:
                counts["not_exclusive_train_table"]+=1;continue
            words=normalize(text)
            if by.get(words)!=({1} if v=="True" else {0}):
                counts["manual_claim_not_joined_consistently"]+=1;continue
            ops=SCAN.findall(expr)
            if not ops or ops[0] not in STUDY:
                counts["not_simple_comparator_or_equality"]+=1;continue
            families[ops[0]]+=1
            counts["joined_manual_comparator"]+=1
            if v!="True":continue
            for neg,flip in alternates(words):
                if by.get(neg)=={0}:
                    match.append((table,text,neg,flip))
                    counts["one_word_original_refuted_candidate"]+=1
    return dict(revision=REV,pins=FILES,tables_in_release=dict(train=len(train),val=len(val),test=len(test)),
            manual_tables=len(boot),manual_exclusive_train_tables=table_count,training_table_overlap=len(shared),
            counts=counts,manual_comparator_families=families,
            exact_flip_candidate_tables=len({i[0] for i in match}),
            paired_programs_certified=0,
            scope="direct labels and exact statement joins only; no verified executable trace for transformed claims; no training",
            wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
