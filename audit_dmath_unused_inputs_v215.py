"""Author full-plan feasibility with extra visible numerical mentions."""
import argparse
from collections import Counter
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from audit_dmath_closed_plans_v212 import scope,SHA,OPS,SYM,trigrams
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context,body_sig,source_overlap
from audit_final_action_clause_v58 import numbers
from audit_grounded_dag_v79 import exact_reference
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic

def convert(r):
    p=SERIAL_ZERO.sub(r"\1",r["question_en"])
    v=[m.group() for m in NUMBER.finditer(p)]
    if not 4<=len(v)<=6 or any(not x.isdigit() for x in v):
        return "not_4_to_6_physical_integers",None
    v=list(map(int,v))
    if len(set(v))!=len(v) or min(v)<1 or max(v)>127 or numbers(p)!=v:
        return "alias_outside_domain_or_pointer_mismatch",None
    src=SERIAL_ZERO.sub(r"\1",r["solution_abst_en"]).split()
    if len(src)!=5 or src!=SERIAL_ZERO.sub(r"\1",r["solution_abst_ko"]).split() or any(not(x.isdigit() or x in OPS) for x in src):
        return "not_exact_bilingual_two_steps",None
    raw=[int(x) for x in src if x.isdigit()]
    if len(raw)!=3 or len(set(raw))!=3 or not set(raw)<=set(v):
        return "not_distinct_existing_author_inputs",None
    stack=[];path=[]
    for t in src:
        if t.isdigit():stack.append(("raw",v.index(int(t))));continue
        if len(stack)<2:return "invalid_tree",None
        y,x=stack.pop(),stack.pop()
        if OPS[t] in ("add","mul") and ((x[0]=="raw" and y[0]=="step") or (x[0]==y[0]=="raw" and x[1]>y[1])):x,y=y,x
        stack.append(("step",len(path)));path.append((OPS[t],x,y))
    if stack!=[("step",1)]:return "invalid_tree",None
    try:
        trace=exact_reference(path,v)
        ans1=Decimal(r["answer_en"]);ans2=Decimal(r["answer_ko"])
        if not (ans1.is_finite() and ans2.is_finite() and ans1==ans2==trace[-1]):raise ValueError
    except (ValueError,InvalidOperation):return "not_exact_answer_or_trace_domain",None
    unused=tuple(i for i,n in enumerate(v) if n not in raw)
    early=min(unused)<max(i for i in range(len(v)) if i not in unused)
    return None,(p,v,path,trace,"".join(SYM[x[0]] for x in path),unused,early)
def audit(a):
    r,before=scope(a,include_rows=True);assert r["admitted"]
    historic=[trigrams(norm(row[1])) for p in before.values() for row in p]
    oldb,oldt,pins=source_overlap({n:getattr(a,n) for n in ("gsm_train","gsm_test","asdiv","svamp")})
    output={};fit_near=[]
    reada={k:getattr(a,k).read_bytes() for k in ("train","test")}
    assert all(sha256(x).hexdigest()==SHA[k] for k,x in reada.items())
    data={k:json.loads(v) for k,v in reada.items()}
    all_fit={norm(row["question_en"]) for row in data["train"].values()}
    for block, rows in data.items():
        co=Counter();got=[];avoid=set();fam=Counter()
        for rid,row in rows.items():
            reason,rec=convert(row)
            if reason:co[reason]+=1;continue
            text=rec[0];q=norm(text);b=body_sig(context(text)[0])
            if q in oldt or b in oldb or q in avoid or (block=="test" and q in all_fit):
                co["known_exact_overlap"]+=1;continue
            tr=trigrams(q)
            if any(5*len(tr&x)>=4*len(tr|x) for x in historic+(fit_near if block=="test" else []) if x):
                co["near_previously_scored_or_fit"]+=1;continue
            avoid.add(q)
            if block=="train":fit_near.append(tr)
            fam[rec[4]]+=1;got.append((rid,*rec))
        output[block]=dict(rows=len(got),early_unused=sum(x[-1] for x in got),families=fam,counts=co,
                            seal=sha256(json.dumps(got,separators=(",",":")).encode()).hexdigest())
    admitted=(output["train"]["rows"]>=60 and output["test"]["rows"]>=24 and output["test"]["early_unused"]>=8
              and all(sum(v>=3 for v in b["families"].values())>=3 for b in output.values()))
    return dict(admitted=admitted,splits=output,source_sha256=SHA,ref_sha256=pins)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,audit(a))
