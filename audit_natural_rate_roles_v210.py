"""Role labels from CogComp's author quantity rates, with certified physical span indices."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,SOURCE_SHA,norm,context,body_sig,source_overlap,check
from screen_cogcomp_full_plan_v205 import inspect
from experiment_queue import atomic

LEX=re.compile(r"[a-z]+|[#%$]",re.I)
CUES={"per","each","every","percent","percentage","apiece","hourly","daily","weekly","monthly","%"}
def tokens(text):
    return tuple(w.lower() for w in LEX.findall(NUMBER.sub("#",text)))
def direct_cue(seq,pos):
    return any(x in CUES for x in seq[max(0,pos-4):pos+5])
def scope(a,*,include_rows=False):
    blob=a.source.read_bytes();assert sha256(blob).hexdigest()==SOURCE_SHA
    data=json.loads(blob,parse_float=Decimal)
    ref={k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")}
    oldbody,oldtext,pins=source_overlap(ref)
    prev1={x[0] for x in check(a.source,ref,include_rows=True)[1]}
    prev2={x[0] for x in inspect(a.source,ref,include_rows=True)[1]}
    train=[];held=[];inv=[];seen=set();stats=Counter();by={k:Counter() for k in ("train","held")}
    for r in data:
        oid=r["iIndex"]
        if oid in prev1|prev2:
            stats["past_arithmetic_eval_inventory"]+=1;continue
        q=r["sQuestion"];sig=norm(q);b=body_sig(context(q)[0])
        if sig in seen or sig in oldtext or b in oldbody:
            stats["overlap_normalized"]+=1;continue
        actual=[Decimal(m.group()) for m in NUMBER.finditer(q)]
        labels=r["rates"];align=r["lAlignments"]
        if not 2<=len(actual)<=8 or actual!=r["quants"] or sorted(align)!=list(range(len(actual))):
            stats["not_all_visible_aligned_leaves"]+=1;continue
        if len(labels)!=len(set(labels)) or any(type(x) is not int or not -1<=x<len(actual) for x in labels):
            stats["unknown_rate_index"]+=1;continue
        tv=tokens(q);loc=tuple(i for i,t in enumerate(tv) if t=="#")
        if len(loc)!=len(actual):raise ValueError("physical number token drift")
        lab=tuple(int(i in labels) for i in range(len(loc)))
        key=b or sig
        split="held" if int(sha256(key.encode()).hexdigest()[:8],16)%4==0 else "train"
        seen.add(sig);bucket=held if split=="held" else train
        bucket.append((tv,loc,lab))
        inv.append((oid,split,lab))
        c=by[split];c["groups"]+=1;c["spans"]+=len(lab);c["positive"]+=sum(lab)
        c["positive_no_local_cue"]+=sum(y and not direct_cue(tv,p) for p,y in zip(loc,lab))
        c["question_marker"]+=int(-1 in labels)
    t,h=by["train"],by["held"]
    receipt=dict(admitted=t["groups"]>=220 and h["groups"]>=70 and t["positive"]>=35 and h["positive"]>=15,
                 has_hard_subgroup=h["positive_no_local_cue"]>=10,counts=stats,splits=by,
                 source_sha256=SOURCE_SHA,pins=pins,seal=sha256(json.dumps(inv).encode()).hexdigest())
    return (receipt,train,held) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("source","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--threads",required=True,type=int,choices=(1,))
    a=p.parse_args();atomic(a.out,scope(a))
