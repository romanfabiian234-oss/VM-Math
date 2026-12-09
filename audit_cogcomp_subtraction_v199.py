"""Check authored equation alignment and natural opposite-direction pairs; no inference."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from experiment_queue import atomic

SOURCE_SHA = "a1fdbc08df5afe418ab0d72b530114712f20e73ed5a8ac9c4f5c3147e3272a25"
NUMBER = re.compile(r"(?<![-\w.,])\d+(?:\.\d+)?(?![\w]|\.\d|,\d)")
EQ = re.compile(r"X=\((\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\)")
SPLIT = re.compile(r"(?<!\d)\.(?!\d)\s+")

def norm(text):
    return " ".join(re.findall(r"[a-z]+|#",NUMBER.sub("#",text.lower())))

def context(text):
    pieces = SPLIT.split(text.strip())
    return " ".join(pieces[:-1]).strip(), pieces[-1]

def body_sig(body):
    b = norm(body)
    return b if len(b.split()) >= 8 and "#" in b else None

def source_overlap(reference):
    bodies, full, checksums = set(),set(),{}
    def add(body,question):
        full.add(norm(body+" "+question))
        b=body_sig(body)
        if b:bodies.add(b)
    for key,file in reference.items():
        blob=file.read_bytes();checksums[key]=sha256(blob).hexdigest()
        if key == "asdiv":
            for p in ET.fromstring(blob).iter("Problem"):
                add(p.findtext("Body",default=""),p.findtext("Question",default=""))
        elif key == "svamp":
            for p in json.loads(blob):
                add(p["Body"],p["Question"])
        else:
            for line in blob.splitlines():
                if line:
                    add(*context(json.loads(line)["question"]))
    return bodies,full,checksums

def check(src,refs, *, include_rows=False):
    blob=src.read_bytes()
    assert sha256(blob).hexdigest()==SOURCE_SHA
    rows=json.loads(blob,parse_float=Decimal)
    overlap,full,checksums=source_overlap(refs)
    groups=defaultdict(lambda:defaultdict(set)); dirs=Counter()
    fail=Counter(); fin=set(); signatures=[]; unique=[]
    for row in rows:
        eqs=row["lEquations"]
        match=EQ.fullmatch(eqs[0].replace(" ","")) if len(eqs)==1 else None
        if not match:
            fail["not_single_subtraction"]+=1; continue
        a,b=map(Decimal,match.groups())
        q=row["sQuestion"]
        quants=[Decimal(m.group()) for m in NUMBER.finditer(q)]
        if len(quants)!=2 or quants!=list(map(Decimal,row["quants"])) or not all(x>0 and x==x.to_integral_value() for x in quants) or a==b:
            fail["not_exact_two_distinct_physical_positive_integer_spans"]+=1; continue
        align=row["lAlignments"]
        if sorted(align)!=[0,1] or (a,b)!=tuple(quants[i] for i in align) or row["lSolutions"]!=[a-b]:
            fail["authored_alignment_or_replay_mismatch"]+=1; continue
        body, question=context(q)
        if not body or not question.rstrip().endswith("?"):
            fail["no_separated_interrogative"]+=1; continue
        if norm(q) in full or body_sig(body) in overlap:
            fail["known_masked_question_or_body_overlap"]+=1; continue
        # Keep physical values in the body key; exact-phrase masking does not create a pair.
        key=(" ".join(re.findall(r"[a-z]+|\d+(?:\.\d+)?",body.lower())),tuple(map(str,quants)))
        direction=tuple(align)
        direction_name="first_minus_second" if direction==(0,1) else "second_minus_first"
        groups[key][direction].add(norm(question))
        if norm(q) not in fin:
            fin.add(norm(q)); dirs[direction_name]+=1
            signatures.append([row["iIndex"], direction_name, sha256(norm(q).encode()).hexdigest()])
            unique.append((row["iIndex"],q,direction[0],tuple(map(int,quants))))
    paired=sum(any(x!=y for x in role.get((0,1),set()) for y in role.get((1,0),set()))
               for role in groups.values())
    receipt={"examined":len(rows),"ordered_distinct_masked_forms":dirs,"contexts":len(groups),
            "opposite_direction_contexts":paired,"minimum_pair_contexts":24,"admitted":paired>=24,
            "rejections":fail,"reference_checksums":checksums,
            "source_sha256":SOURCE_SHA,"eligible_inventory_sha256":sha256(json.dumps(signatures).encode()).hexdigest()}

    return (receipt,unique) if include_rows else receipt

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for name in ("source","gsm-train","gsm-test","svamp","asdiv","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--threads",required=True,type=int,choices=(1,))
    a=p.parse_args()
    atomic(a.out,check(a.source,{x:getattr(a,x) for x in ("gsm_train","gsm_test","svamp","asdiv")}))
