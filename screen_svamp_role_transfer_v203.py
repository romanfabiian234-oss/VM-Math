"""Author source-only SVAMP transfer scope for frozen natural role encoders."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context
from audit_svamp_two_step_scope_v50 import cohort,SOURCE_SHA256,SERIAL_ZERO
from experiment_queue import atomic
from screen_natural_role_training_v201 import inspect, FORM

def triples(s):
    w=s.split()
    return set(zip(w,w[1:],w[2:]))

def inspect_transfer(source,asdiv,gsm,*,include_rows=False):
    blob=source.read_bytes()
    assert sha256(blob).hexdigest()==SOURCE_SHA256
    previous={row["id"] for row in cohort(source,gsm)[0]}
    _receipt,parts=inspect(asdiv,gsm,include_rows=True)
    all_text=[x[0] for part in parts.values() for x in part]
    exact={norm(s) for s in all_text}
    exact_body={norm(context(s)[0]) for s in all_text if len(norm(context(s)[0]).split())>=8}
    grams=[triples(s) for s in exact]
    counts=Counter();totals=Counter();rows=[];inventory=[];seen=set()
    for r in json.loads(blob,parse_float=Decimal):
        counts["seen"]+=1
        if r["ID"] in previous:
            counts["previous_two_step_scope"]+=1;continue
        m=FORM.fullmatch(SERIAL_ZERO.sub(r"\1",r["Equation"]).strip())
        if not m:
            counts["not_direct_subtraction"]+=1;continue
        a,b=map(int,m.groups()[:2])
        body,q=r["Body"],r["Question"]
        s=body+" "+q
        printed=NUMBER.findall(s)
        if len(printed)!=2 or not all(p.isdigit() for p in printed):
            counts["not_two_physical_whole_values"]+=1;continue
        vals=tuple(map(int,printed))
        if not(0<a!=b>0) or sorted(vals)!=sorted((a,b)) or a-b!=r["Answer"]:
            counts["not_exact_aligned"]+=1;continue
        sig=norm(s); bkey=norm(body); g=triples(sig)
        if sig in exact or bkey in exact_body:
            counts["asdiv_exact_overlap"]+=1;continue
        if any(100*len(g & h)>=65*len(g|h) for h in grams if h):
            counts["asdiv_near_copy"]+=1;continue
        key=bkey if len(bkey.split())>=8 else sig
        if key in seen:
            counts["duplicate_body"]+=1;continue
        seen.add(key)
        role=int(vals[0]!=a)
        totals[role]+=1;rows.append((r["ID"],s,role,vals))
        inventory.append((r["ID"],sha256(sig.encode()).hexdigest(),role))
    receipt=dict(counts=counts,eligible=len(rows),directions=totals,
                admitted=len(rows)>=50 and all(totals[k]>=12 for k in (0,1)),
                source_sha256=SOURCE_SHA256,
                seal=sha256(json.dumps(inventory).encode()).hexdigest())
    return (receipt,rows) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","asdiv","gsm-train","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,required=True,choices=(1,))
    a=p.parse_args();atomic(a.out,inspect_transfer(a.source,a.asdiv,a.gsm_train))
