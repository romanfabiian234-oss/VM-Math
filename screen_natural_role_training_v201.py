"""Author label preflight for natural subtraction orientation; no model inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context
from experiment_queue import atomic

PIN = {"asdiv":"ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929",
       "gsm_train":"17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"}
FORM=re.compile(r"^\(?\s*(\d+)\s*-\s*(\d+)\s*\)?(?:\s*=\s*(-?\d+))?$")
ANS=re.compile(r"^(-?\d+)(?:\s*\([^()]*\))?$")
def samples(data):
    for p in ET.fromstring(data["asdiv"]).iter("Problem"):
        b,q,f,a=(p.findtext(x,default="") for x in ("Body","Question","Formula","Answer"))
        yield "asdiv",b,q,f, a
    for line in data["gsm_train"].splitlines():
        if not line:continue
        p=json.loads(line)
        b,q=context(p["question"])
        trace=re.findall(r"<<([^<>]+)>>",p["answer"])
        solution=p["answer"].rsplit("####",1)
        yield "gsm_train",b,q,trace[0] if len(trace)==1 else "",solution[-1] if len(solution)==2 else ""
def inspect(a,g, *, include_rows=False):
    data={"asdiv":a.read_bytes(),"gsm_train":g.read_bytes()}
    assert {k:sha256(v).hexdigest() for k,v in data.items()}==PIN
    counts={k:Counter() for k in data}
    groups={}; forms={}; examples={}
    for src,body,q,eq,ans in samples(data):
        c=counts[src];c["seen"]+=1
        f,y=FORM.fullmatch(eq.strip()),ANS.fullmatch(ans.strip())
        if not f or not y:
            c["no_exact_authored_subtraction"]+=1;continue
        x1,x2=map(int,f.groups()[:2]); answer=int(y[1])
        text=body+" "+q
        spans=NUMBER.findall(text)
        if any(not s.isdigit() for s in spans) or len(spans)!=2:
            c["not_two_visible_integer_spans"]+=1;continue
        vals=list(map(int,spans))
        if not (0<x1!=x2>0) or sorted(vals)!=sorted((x1,x2)) or x1-x2!=answer or f[3] is not None and int(f[3])!=answer:
            c["physical_alignment_or_replay_mismatch"]+=1;continue
        n=norm(text); grp=norm(body) if body else n; label=int(vals[0]!=x1)
        if len(grp.split())<6 or "#" not in grp:grp=n
        keys=forms.setdefault(n,set())
        keys.add(src)
        examples.setdefault((grp,n,label),(text,label,tuple(vals)))
        groups.setdefault(grp,{}).setdefault(n,set()).add(label)
        c[f"candidates_dir{label}"]+=1
    slices={k:Counter() for k in ("fit","dev")}
    inventory=[]; partitions={"fit":[],"dev":[]}
    for grp, grouped in sorted(groups.items()):
        k="dev" if int(sha256(grp.encode()).hexdigest()[:8],16)%4==0 else "fit"
        counter=slices[k]; labels=set()
        for n, values in grouped.items():
            if len(values)!=1:
                counter["ambiguous_form"]+=1;continue
            label=next(iter(values)); labels.add(label);counter[f"dir{label}_forms"]+=1
            inventory.append((sha256(n.encode()).hexdigest(),k,label))
            partitions[k].append(examples[grp,n,label])
        if labels:
            counter["groups"]+=1
            for label in labels:counter[f"dir{label}_groups"]+=1
    ok=all(slices[k]["groups"]>=n and slices[k]["dir1_groups"]>=r and slices[k]["dir0_groups"]>=r
           for k,n,r in (("fit",100,25),("dev",36,10)))
    receipt=dict(admitted=ok,counts=counts,split=slices,pinned_source_sha256=PIN,
                joint_exact_forms=sum(len(x)>1 for x in forms.values()),
                receipt=sha256(json.dumps(inventory).encode()).hexdigest())
    assert not ({norm(x[0]) for x in partitions["fit"]} & {norm(x[0]) for x in partitions["dev"]})
    return (receipt, partitions) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("asdiv","gsm-train","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,inspect(a.asdiv,a.gsm_train))
