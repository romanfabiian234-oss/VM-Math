"""Matched DAG replay with broader wording; never uses held text or outcomes."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

R=re.compile(r"(\d+) (labels|yards|dollars|minutes) per unit of (labels|yards|dollars|minutes)")
TOK=re.compile(r"[a-z]+|[0-9]|[^\w\s]",re.I)
FORMS=(
    "Every unit of {z} at the {entity} gives {r} {a}.",
    "For a unit of {z}, the {entity} records {r} {a}.",
    "The {entity} only needs a unit of {z} to get {r} {a}.",
    "{r} {a} go with each unit of {z} at the {entity}.",
    "At the {entity}, each unit of {z} produces {r} {a}.",
    "A unit of {z} and {r} {a} go together in the record for the {entity}.",
)
TRAIN_SHA="0552613ca32637b44972093d92eefc95bae19ce379ffeafabdd6c25c9254d1c7"


def words(q):
    return TOK.findall(q.lower())


def transform(r,style):
    text=r["text"]
    m,=tuple(R.finditer(text))
    earlier=text.rfind(". ",0,m.start())
    end=text.find(". ",m.end())
    lo=0 if earlier<0 else earlier+2
    hi=end+1 if end>=0 else len(text)
    assert "." not in text[lo:hi-1]
    before=[int(x) for x in re.findall(r"\d+",text)]
    embedded=[int(x) for x in re.findall(r"\d+",text[lo:hi])]
    rate,a,z=m.groups()
    phrase=FORMS[style].format(entity=r["noun"],r=rate,a=a,z=z)
    if len(embedded)==2:
        t,=tuple(x for x in embedded if x!=int(rate))
        period=f"The work period lasts {t} minutes."
        phrase=(period+" "+phrase) if style%2 else (phrase+" "+period)
    elif len(embedded)!=1:
        raise ValueError("unexpected rate terms")
    new=text[:lo]+phrase+text[hi:]
    after=[int(x) for x in re.findall(r"\d+",new)]
    if set(before)!=set(after) or len(before)!=len(after) or len(set(after))!=len(after):
        raise ValueError("changed the visible numerical problem")
    result=deepcopy(r)
    index={v:j for j,v in enumerate(after)}
    def f(j):
        return index[before[j]] if j<len(before) else j
    result["text"]=new
    for field in ("quantity_dimensions","quantity_roles"):
        result[field]=[r[field][before.index(x)] for x in after]
    result["plan"]=[(op,f(x),f(y)) for op,x,y in r["plan"]]
    return result


def build(source,vocab_ref,out):
    b=source.read_bytes()
    if sha256(b).hexdigest()!=TRAIN_SHA:
        raise ValueError("arguments must be the sealed TRAIN rows")
    info={}
    out.mkdir(parents=True,exist_ok=True)
    with np.load(vocab_ref,allow_pickle=False) as z:
        full=set(z["vocab"].tolist())
        c=json.loads(str(z["metadata"]))
        if c.get("typed_quantity_source")!=TRAIN_SHA or c.get("typed_quantity_supervision")!="detached":
            raise ValueError("use the published detached arm solely as vocabulary registry")
    lines=[]
    length_old=length_new=0
    changes=Counter();seen=set()
    for i,raw in enumerate(b.splitlines()):
        pair=json.loads(raw)
        style=-1 if i%5==0 else (i//5)%len(FORMS)
        older=pair["variants"]
        if style>=0:
            pair["variants"]=[transform(a,style) for a in older]
        p,q=pair["variants"]
        if Counter(words(p["text"]))!=Counter(words(q["text"])):
            raise ValueError("reciprocal words no longer match")
        for old,new in zip(older,(p,q),strict=True):
            w=words(new["text"])
            length_old+=len(words(old["text"]))
            length_new+=len(w)
            seen.update(w)
            if set(w)-full:
                raise ValueError(f"new vocabulary allocation {set(w)-full}")
        changes[str(style)]+=1
        lines.append(json.dumps(pair,sort_keys=True,separators=(",",":")))
    original_tokens={w for l in b.splitlines() for x in json.loads(l)["variants"] for w in words(x["text"])}
    if original_tokens-seen:
        raise ValueError("a token in the matched detached arm would disappear")
    output=("\n".join(lines)+"\n").encode()
    path=out/"train.jsonl"
    if path.exists() and path.read_bytes()!=output:
        raise FileExistsError(path)
    path.write_bytes(output)
    info["train"]=dict(pairs=len(lines),bytes=len(output),sha256=sha256(output).hexdigest())
    info.update(old_sha256=TRAIN_SHA,variants=dict(changes),old_tokens=length_old,new_tokens=length_new)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("vocab",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.train,a.vocab,a.out),sort_keys=True,indent=2))
