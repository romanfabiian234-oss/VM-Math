"""Produce private English passages without any labels, and a separate keyed author map."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from audit_dmath_fraction_scope import amount_mentions,check,expression,norm,skeleton,source

RULE="dmath-149a740-integer-author-2026-12-08-v1"


def atomic(path,v):
    txt=(json.dumps(v,ensure_ascii=False,separators=(",",":"))+"\n").encode()
    temp=path.with_suffix(".tmp")
    temp.write_bytes(txt);temp.replace(path)
    return sha256(txt).hexdigest()


def run(d):
    train=source(d.source,"train");test=source(d.source,"test")
    outside={skeleton(v["question_en"]) for v in test.values()}
    old=json.loads(d.old_inputs.read_text())
    outside.update(skeleton(a["story"]+" "+a["question"]) for a in old)
    eligible={k:[] for k in ("ADD","SUB")};used=set()
    for idx,rec in sorted(train.items(),key=lambda x:sha256((RULE+":"+x[0]).encode()).hexdigest()):
        txt=rec["question_en"]
        group=skeleton(txt)
        why,c=check(rec)
        if c is None or c[1]!="integer" or group in outside or group in used or not 10<=len(group.split())<=50:
            continue
        if any(ch in txt for ch in ("?\n","①","②","③","④","⑤")):
            continue
        used.add(group)
        op=c[0]
        p=amount_mentions(txt)
        action,a,b=expression(rec["solution_abst_en"],set())
        expect=Fraction(norm(rec["answer_en"]).strip())
        eligible[op].append(dict(source_id=idx,text=txt,op=action,operands=[str(a),str(b)],
                                 mentions=[str(v) for _,v in p],value=str(expect)))
    selected=eligible["ADD"][:8]+eligible["SUB"][:8]
    if len(selected)!=16:raise ValueError("insufficient first-stage category balance")
    selected.sort(key=lambda x:sha256((RULE+"-shuffle:"+x["source_id"]).encode()).hexdigest())
    packet=[];key={}
    for i,row in enumerate(selected):
        code=f"D{i+1:02d}"
        packet.append(dict(id=code,question=row["text"]))
        key[code]={k:v for k,v in row.items() if k!="text"}
    d.output.mkdir(parents=True,exist_ok=True)
    return dict(packet_sha256=atomic(d.output/"questions.private.json",packet),
                key_sha256=atomic(d.output/"map.private.json",key),n=len(packet),
                candidates_after_filters={k:len(v) for k,v in eligible.items()},source_split="author TRAIN retained held-only",
                algorithm=RULE)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--old-inputs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a),indent=2,allow_nan=False))
