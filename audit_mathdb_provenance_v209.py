"""Stream the author XLSX annotations without extracting raw questions to disk."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from experiment_queue import atomic
from screen_natural_role_training_v201 import PIN

SOURCE_SHA="8ce07fae932f0b58f1a2ba2643a86bd4d99ed421916d14548ef59b0a17372948"
GSM_TEST_SHA="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
NS="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
def normalized(s):
    return " ".join(s.lower().replace("’","'").split())
def digest(s):return sha256(normalized(s).encode()).hexdigest()
def worksheet(file):
    with ZipFile(file) as z:
        with z.open("xl/worksheets/sheet1.xml") as io:
            root=None
            cols=None
            for event,node in ET.iterparse(io,events=("start","end")):
                if event=="start" and node.tag==NS+"sheetData":root=node
                if event!="end" or node.tag!=NS+"row":continue
                def value(c):
                    x=c.find(NS+"v")
                    if x is not None:return x.text or ""
                    return "".join(t.text or "" for t in c.iter(NS+"t"))
                cells={re.match(r"[A-Z]+",c.attrib["r"])[0]:value(c) for c in node.findall(NS+"c")}
                if cols is None:
                    cols={v:k for k,v in cells.items()}
                    assert all(n in cols for n in ("id","instance","Original_Dataset","question","original_question","Arg-1-Text","Arg-2-Text","Sense"))
                else:
                    yield {n:cells.get(cols[n],"") for n in cols}
                node.clear()
                if root is not None:root.remove(node)
def gsm(file,pin):
    raw=file.read_bytes();assert sha256(raw).hexdigest()==pin
    return {digest(json.loads(line)["question"]) for line in raw.splitlines() if line}
def occurrences(text,span):
    if not span:return []
    return [m.start() for m in re.finditer(r"(?<!\w)"+re.escape(span)+r"(?!\w)",text)]
def audit(a):
    assert sha256(a.source.read_bytes()).hexdigest()==SOURCE_SHA
    train=gsm(a.gsm_train,PIN["gsm_train"]);test=gsm(a.gsm_test,GSM_TEST_SHA)
    assert not train & test
    counts=Counter();roots=defaultdict(set); senses=defaultdict(set);unique=Counter()
    instance=set()
    for r in worksheet(a.source):
        key=int(r["id"])
        counts["rows"]+=1
        instance.add((r["Original_Dataset"],key,r["instance"]))
        h=digest(r["original_question"])
        loc="gsm8k_test" if h in test else "gsm8k_train" if h in train else "not_matched"
        roots[key].add(loc)
        s=normalized(r["question"]);x=normalized(r["Arg-1-Text"]);y=normalized(r["Arg-2-Text"])
        l,rp=occurrences(s,x),occurrences(s,y)
        if len(l)!=1 or len(rp)!=1 or l[0]+len(x)>rp[0]:
            counts["nonunique_missing_or_unordered_span"]+=1;continue
        lab=r["Sense"]
        unique[lab]+=1;senses[lab].add(key)
    tags=Counter("mixed" if len(v)!=1 else next(iter(v)) for v in roots.values())
    trainable=sum(v=={"gsm8k_train"} for v in roots.values())
    return dict(source_sha256=SOURCE_SHA,counts=counts,instances=len(instance),root_templates=len(roots),
                roots_by_split=tags,train_only_template_candidates=trainable,
                unique_span_counts=unique,unique_span_template_counts={k:len(v) for k,v in senses.items()},
                training_admitted=False,
                quarantine="No fit: derived symbolic variants, official TEST lineage not trainable; preserve novel visible-role benchmark boundaries.")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","gsm-train","gsm-test","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",required=True,type=int,choices=(1,))
    a=p.parse_args();atomic(a.out,audit(a))
