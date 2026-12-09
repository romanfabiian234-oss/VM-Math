"""Human FrameNet transfer roles: strict natural quantity lexical gap."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re,xml.etree.ElementTree as ET
from zipfile import ZipFile
from experiment_queue import atomic

PIN="22f6aad6fb799ba4dbed0440714e1118442ad7d7345351de37428581284f471c"
NS={"f":"http://framenet.icsi.berkeley.edu"}
SRC="framenet_v17/"
TRAIN_VERB={"give","receive","deliver","pass","accept","hand"}
PRON={"i","me","you","he","him","she","her","they","them","us","we","it","who","whom"}
HEDGE=re.compile(r"\b(?:not|never|would|could|should|might|may|will|if|offer(?:ed|s)?|promis(?:ed|es)|intended|planned|wanted|asked|refused)\b",re.I)
NUM=re.compile(r"(?<![\w.-])\d+(?![\w.]|,\d)")
def sha(path):
    h=sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def fields(a,layer):
    return [x.attrib for x in a.findall(f"f:layer[@name='{layer}'][@rank='1']/f:label",NS)]
def spans(text,a):
    fe=fields(a,"FE");names=("Donor","Recipient","Theme")
    out={}
    for name in names:
        z=[s for s in fe if s["name"]==name]
        if len(z)!=1 or "start" not in z[0] or "end" not in z[0]:return None
        start,end=(int(z[0][k]) for k in ("start","end"))
        if not 0<=start<=end<len(text):return None
        out[name]=(start,end)
    for j,(s,e) in enumerate(out.values()):
        if any(not(e<a or b<s) for a,b in list(out.values())[j+1:]):return None
    target=fields(a,"Target")
    if len(target)!=1 or "start" not in target[0] or "end" not in target[0]:return None
    ti,tj=int(target[0]["start"]),int(target[0]["end"])
    if not 0<=ti<=tj<len(text):return None
    if any(not(tj<s or e<ti) for s,e in out.values()):return None
    return out
def run(p):
    assert sha(p)==PIN
    counts=Counter();units=Counter();by=Counter();held=[];seen=set()
    with ZipFile(p) as z:
        paths=set(z.namelist())
        for frame in ("Giving","Receiving"):
            root=ET.fromstring(z.read(SRC+f"frame/{frame}.xml"))
            for u in root.findall("f:lexUnit[@POS='V']",NS):
                lu=u.attrib["name"].removesuffix(".v"); member=SRC+f"lu/lu{u.attrib['ID']}.xml"
                if member not in paths:
                    counts["lexical_unit_no_annotated_file"]+=1;continue
                r=ET.fromstring(z.read(member))
                for sent in r.findall(".//f:sentence",NS):
                    text=sent.findtext("f:text",default="",namespaces=NS);counts["sentences"]+=1
                    if not text.strip():continue
                    ident=(sent.attrib.get("ID"),text.strip())
                    if ident in seen:continue
                    seen.add(ident)
                    for ann in sent.findall("f:annotationSet[@status='MANUAL']",NS):
                        counts["manual_annotations"]+=1
                        fs=spans(text,ann)
                        if not fs:
                            counts["missing_or_overlapping_explicit_spans"]+=1;continue
                        counts["all_three_explicit"]+=1
                        if lu.split()[0] in TRAIN_VERB:
                            counts["source_verb_already_seen"]+=1;continue
                        counts["explicit_new_lexeme"]+=1
                        q=list(NUM.finditer(text))
                        if len(q)!=1 or not 0<int(q[0].group())<=127 or not(fs["Theme"][0]<=q[0].start()<q[0].end()<=fs["Theme"][1]+1):
                            counts["no_single_exact_theme_quantity"]+=1;continue
                        p=[re.findall(r"[a-z]+",text[x:y+1].lower()) for x,y in (fs["Donor"],fs["Recipient"])]
                        if any(not words or words[-1] in PRON for words in p) or HEDGE.search(text):
                            counts["pronoun_or_overt_uncertainty"]+=1;continue
                        order="donor_first" if fs["Donor"][0]<fs["Recipient"][0] else "recipient_first"
                        units[lu]+=1;by[order]+=1
                        held.append((sent.attrib.get("ID"),lu,sha256(text.encode()).hexdigest(),order))
                        break
    return dict(admitted=len(held)>=30 and len(units)>=4 and min(by[k] for k in ("donor_first","recipient_first"))>=10,
                counts=counts,groups=len(held),lexical_units=units,orders=by,source_sha256=PIN,
                seal=sha256(json.dumps(held).encode()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,run(a.source))
