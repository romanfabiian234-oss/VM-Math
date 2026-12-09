"""Pinned author DMath RPN and physical numeral admission. No source code execution."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from operator import add,sub,mul
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context,body_sig,source_overlap
from audit_grounded_dag_v79 import exact_reference
from audit_final_action_clause_v58 import numbers
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic

SHA={"train":"8c18e591d4e81072107887c1297dcc5971757e548b7d79069e28f01ac85703d8",
     "test":"2e177f353de07ff3937b0eab2b5cf49d8675b806195622a2505e8aebc992a394"}
OPS={"[OP_ADD]":"add","[OP_SUB]":"sub","[OP_MUL]":"mul"}
SYM=dict(add="+",sub="-",mul="*")
def trigrams(s):
    w=s.split();return frozenset(zip(w,w[1:],w[2:]))
def source_plan(r):
    p=SERIAL_ZERO.sub(r"\1",r["question_en"])
    raw=SERIAL_ZERO.sub(r"\1",r["solution_abst_en"]).split()
    ko=SERIAL_ZERO.sub(r"\1",r["solution_abst_ko"]).split()
    if len(raw)!=5 or any(not (t in OPS or re.fullmatch(r"\d+",t)) for t in raw):
        return "not_exact_simple_rpn",None
    if raw!=ko:
        return "author_language_trace_disagreement",None
    gold=Decimal(r["answer_en"]) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?",r["answer_en"].strip()) else None
    if gold is None or gold!=gold.to_integral_value() or not 0<=gold<=127:
        return "answer_outside_domain",None
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?",r["answer_ko"].strip()) or Decimal(r["answer_ko"])!=gold:
        return "author_language_answer_disagreement",None
    raw_values=[int(t) for t in raw if t.isdigit()]
    physical=[m.group() for m in NUMBER.finditer(p)]
    if len(raw_values)!=3 or len(set(raw_values))!=3 or len(physical)!=3 or not all(x.isdigit() for x in physical):
        return "not_three_unique_physical_numerals",None
    vals=list(map(int,physical))
    if sorted(vals)!=sorted(raw_values) or numbers(p)!=vals or min(vals)<1 or max(vals)>127:
        return "not_exact_lexical_mapping_or_domain",None
    stack=[];path=[]
    for t in raw:
        if t.isdigit():
            stack.append(("raw",vals.index(int(t))));continue
        if len(stack)<2:return "bad_rpn",None
        y,x=stack.pop(),stack.pop();op=OPS[t]
        if op in ("add","mul") and ((x[0]=="raw" and y[0]=="step") or (x[0]==y[0]=="raw" and x[1]>y[1])):
            x,y=y,x
        stack.append(("step",len(path)));path.append((op,x,y))
    if stack!=[("step",1)] or len(path)!=2:return "bad_rpn",None
    try:trace=exact_reference(path,vals)
    except ValueError:return "intermediate_outside_domain",None
    if trace[-1]!=gold:return "replay_mismatch",None
    return None,(p,vals,path,trace,"".join(SYM[x[0]] for x in path))
def scope(a,*,include_rows=False):
    pins={};bodies,previous,refs=source_overlap({k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")})
    o={};allrows={};train_text=[];train_template=[]
    for split in ("train","test"):
        raw=getattr(a,split).read_bytes();pins[split]=sha256(raw).hexdigest()
        assert pins[split]==SHA[split]
        data=json.loads(raw);assert len(data)==dict(train=7943,test=2079)[split]
        counts=Counter();families=Counter();seen=set();selected=[]
        for rid,r in data.items():
            reason,row=source_plan(r)
            if reason:
                counts[reason]+=1;continue
            text=row[0];sig=norm(text);b=body_sig(context(text)[0])
            if sig in seen or sig in previous or b in bodies:
                counts["exact_masked_overlap"]+=1;continue
            g=trigrams(sig)
            if split=="test" and (b in train_template or any(5*len(g&t)>=4*len(g|t) for t in train_text if t)):
                counts["train_near_duplicate"]+=1;continue
            seen.add(sig)
            if split=="train":
                train_text.append(g)
                if b:train_template.append(b)
            families[row[-1]]+=1;selected.append((rid,*row))
        if split=="train":previous|=seen
        allrows[split]=selected
        o[split]=dict(rows=len(selected),families=families,categories=Counter(data[r[0]]["category"] for r in selected),
                      rejections=counts,seal=sha256(json.dumps(selected,separators=(",",":")).encode()).hexdigest())
    def ok(split,min_rows):
        return o[split]["rows"]>=min_rows and sum(v>=5 for v in o[split]["families"].values())>=3
    receipt=dict(admitted=ok("train",60) and ok("test",30),splits=o,source_sha256=pins,reference_sha256=refs)
    return (receipt,allrows) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,scope(a))
