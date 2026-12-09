"""New one-op text evidence from a pinned bilingual human data release."""
import argparse
from collections import Counter
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import json
from operator import add,sub,mul
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context,body_sig,source_overlap
from audit_dmath_closed_plans_v212 import SHA,OPS,trigrams
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic

F={"add":add,"sub":sub,"mul":mul}

def atom(r):
    exp=SERIAL_ZERO.sub(r"\1",r["solution_abst_en"]).split()
    if len(exp)!=3 or exp!=SERIAL_ZERO.sub(r"\1",r["solution_abst_ko"]).split() or exp[2] not in OPS:
        return "not_one_matching_operation",None
    if not all(re.fullmatch(r"\d+",x) for x in exp[:2]):return "not_integer_literal_operator",None
    body,q=context(SERIAL_ZERO.sub(r"\1",r["question_en"]))
    if not body or not q.rstrip().endswith("?") or re.search(r"\d",q) or len(body.split())<7:
        return "not_separated_body_and_linguistic_question",None
    if re.search(r"\d\s*[+*/=]\s*\d",body):return "arithmetic_symbol_prompt",None
    phys=[m.group() for m in NUMBER.finditer(body)]
    a,b=map(int,exp[:2])
    if len(phys)!=2 or any(not x.isdigit() for x in phys) or not (1<=a<=127 and 1<=b<=127 and a!=b):
        return "not_two_distinct_physical_domain_values",None
    vals=tuple(map(int,phys))
    if set(vals)!={a,b}:return "author_operands_not_exact_physical_anchors",None
    op=OPS[exp[2]]; y=F[op](a,b)
    try:
        en=Decimal(r["answer_en"]);ko=Decimal(r["answer_ko"])
        if not (en.is_finite() and ko.is_finite() and en==ko==y and 0<=y<=127 and y not in vals):raise ValueError
    except (InvalidOperation,ValueError):return "not_eligible_exact_replay",None
    reverse=(op=="sub" and vals[0]!=a)
    return None,(body,q,vals,op,reverse,y)

def inspect(a,*,include_rows=False):
    ref={k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")}
    oldb,oldq,pins=source_overlap(ref)
    datasets={};report={};fit_b=set();fit_q=set();fit_near=[]
    for split in ("train","test"):
        blob=getattr(a,split).read_bytes();assert sha256(blob).hexdigest()==SHA[split]
        src=json.loads(blob);c=Counter();o=Counter();seen=set();held=[]
        for rid,row in src.items():
            why,rec=atom(row)
            if why:c[why]+=1;continue
            b,q,*_=rec
            s=norm(b+" "+q);kb=body_sig(b);gram=trigrams(s)
            if s in seen or s in oldq or kb in oldb or (split=="test" and (s in fit_q or kb in fit_b)):
                c["exact_masked_overlap"]+=1;continue
            if split=="test" and any(5*len(gram&t)>=4*len(gram|t) for t in fit_near if t):
                c["fit_near_copy"]+=1;continue
            seen.add(s);o[rec[3]]+=1;c["reversed_subtractions"]+=rec[4]
            if split=="train":
                fit_b.add(kb);fit_q.add(s);fit_near.append(gram)
            held.append((rid,*rec))
        datasets[split]=held
        report[split]=dict(groups=len(held),operations=o,rejections=c,
                           seal=sha256(json.dumps(held,separators=(",",":")).encode()).hexdigest())
    gate=(report["train"]["groups"]>=75 and report["test"]["groups"]>=25 and
          all(report[s]["operations"][o]>=k for s,k in (("train",8),("test",4)) for o in F))
    r=dict(admitted=gate,splits=report,source_sha256=SHA,reference_sha256=pins)
    return (r,datasets) if include_rows else r

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,required=True,choices=(1,))
    a=p.parse_args();atomic(a.out,inspect(a))
