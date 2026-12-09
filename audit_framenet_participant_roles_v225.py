"""FrameNet human donor-recipient span cohort for a distinct role-only diagnostic."""
import argparse
from collections import Counter
from hashlib import sha256
import json,re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from audit_framenet_quantity_roles_v223 import PIN,SRC,NS,TRAIN_VERB,HEDGE,PRON,spans,sha
from experiment_queue import atomic

def replace(text,fs):
    # Name substitution follows mention order, never role.
    spans_order=sorted((fs[k],k) for k in ("Donor","Recipient"))
    end=0;out=[];ground=[]
    for i,((a,b),role) in enumerate(spans_order):
        ident=("mira","rowan")[i]
        m=re.match(r"(?i)^(from|to|by|for|with)\s+",text[a:b+1])
        pre=m.group() if m else ""
        out.extend([text[end:a],pre+ident]);end=b+1
        ground.append((ident,role))
    out.append(text[end:]);return "".join(out),tuple(ground)

def scope(file,*,include_rows=False):
    assert sha(file)==PIN
    out=[]; seen=set();audit=Counter();lu=Counter();order=Counter()
    # Exclude predicate words exposed anywhere in V222 or V224, not just fit.
    exclude=TRAIN_VERB|{"donate","collect","convey","get","turn","acquire","entust","entrust",
                        "forward","supply","transfer","take","reach","send"}
    with ZipFile(file) as z:
        paths=set(z.namelist())
        for frame in ("Giving","Receiving"):
            r=ET.fromstring(z.read(SRC+f"frame/{frame}.xml"))
            for u in r.findall("f:lexUnit[@POS='V']",NS):
                name=u.attrib["name"].removesuffix(".v");path=SRC+f"lu/lu{u.attrib['ID']}.xml"
                if path not in paths or name.split()[0] in exclude:continue
                doc=ET.fromstring(z.read(path))
                for s in doc.findall(".//f:sentence",NS):
                    text=s.findtext("f:text",default="",namespaces=NS)
                    key=" ".join(text.lower().split())
                    if not key or key in seen:continue
                    if HEDGE.search(text) or not 7<=len(text.split())<=55:
                        audit["overt_uncertainty_or_length"]+=1;continue
                    for ann in s.findall("f:annotationSet[@status='MANUAL']",NS):
                        x=spans(text,ann)
                        if x is None:audit["no_complete_disjoint_roles"]+=1;continue
                        a,b=(text[s:t+1].strip().lower() for s,t in (x["Donor"],x["Recipient"]))
                        if a==b or any(n in re.findall(r"[a-z]+",text.lower()) for n in ("mira","rowan")):
                            audit["ambiguous_or_placeholder_collision"]+=1;continue
                        patched,roles=replace(text,x)
                        if not all(re.findall(r"[a-z]+",patched.lower()).count(k)==1 for k,_ in roles):
                            audit["replacement_mismatch"]+=1;continue
                        seen.add(key);lu[name]+=1;order[roles[0][1]]+=1
                        out.append((s.attrib.get("ID"),patched,roles,name));break
    r=dict(scope="role-only manual FE; investigator normalizes supplied participant names by mention order",
           admitted=len(out)>=30 and len(lu)>=4 and min(order[n] for n in ("Donor","Recipient"))>=8,
           groups=len(out),lexical_units=lu,order_first_role=order,rejections=audit,source_sha256=PIN,
           seal=sha256(json.dumps(out).encode()).hexdigest())
    return (r,out) if include_rows else r
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,scope(a.source))
