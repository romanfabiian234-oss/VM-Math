"""Check new author annotations for three-action branch and chain composition."""
import argparse
from collections import Counter
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
from audit_dmath_closed_plans_v212 import SHA,OPS,SYM
from audit_cogcomp_subtraction_v199 import NUMBER,norm,body_sig,context,source_overlap
from audit_final_action_clause_v58 import numbers
from audit_grounded_dag_v79 import exact_reference,connected
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic

def row(r):
    a=SERIAL_ZERO.sub(r"\1",r["solution_abst_en"]).split()
    b=SERIAL_ZERO.sub(r"\1",r["solution_abst_ko"]).split()
    if len(a)!=7 or a!=b or any(not (x in OPS or x.isdigit()) for x in a):return "not_agreed_three_actions",None
    p=SERIAL_ZERO.sub(r"\1",r["question_en"])
    visible=[m.group() for m in NUMBER.finditer(p)]
    literals=[int(x) for x in a if x.isdigit()]
    if len(visible)!=4 or any(not x.isdigit() for x in visible) or len(set(literals))!=4:
        return "not_four_distinct_visible_integers",None
    v=list(map(int,visible))
    if sorted(v)!=sorted(literals) or min(v)<1 or max(v)>127 or v!=numbers(p):
        return "author_values_not_physically_aligned_or_outside_domain",None
    s=[];plan=[]
    for x in a:
        if x.isdigit():s.append(("raw",v.index(int(x))));continue
        if len(s)<2:return "invalid_topology",None
        hi,lo=s.pop(),s.pop()
        if OPS[x] in ("add","mul") and ((lo[0]=="raw" and hi[0]=="step") or (lo[0]==hi[0] and lo[1]>hi[1])):
            lo,hi=hi,lo
        s.append(("step",len(plan)));plan.append((OPS[x],lo,hi))
    if len(plan)!=3 or s!=[("step",2)] or not connected(plan):return "invalid_topology",None
    try:
        y=exact_reference(plan,v)
        u,w=(Decimal(r[f"answer_{lang}"]) for lang in ("en","ko"))
        if not (u.is_finite() and w.is_finite() and u==w==y[-1]):raise ValueError
    except (ValueError,InvalidOperation):return "answer_or_trace_outside_exact_domain",None
    grouped="branch" if plan[-1][1][0]==plan[-1][2][0]=="step" else "chain"
    return None,(p,v,plan,y,grouped,"".join(SYM[z[0]] for z in plan))
def inspect(a):
    oldb,oldq,pins=source_overlap({k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")})
    inputs={k:getattr(a,k).read_bytes() for k in ("train","test")}
    assert all(sha256(v).hexdigest()==SHA[k] for k,v in inputs.items())
    src={k:json.loads(v) for k,v in inputs.items()}
    all_train={norm(x["question_en"]) for x in src["train"].values()}
    d={}
    for split,rows in src.items():
        c=Counter();families=Counter();shapes=Counter();kept=[];seen=set()
        for rid,item in rows.items():
            reason,res=row(item)
            if reason:c[reason]+=1;continue
            q=norm(res[0]);body=body_sig(context(res[0])[0])
            if q in seen or q in oldq or body in oldb or (split=="test" and q in all_train):
                c["known_exact_overlap"]+=1;continue
            seen.add(q);families[res[-1]]+=1;shapes[res[-2]]+=1;kept.append((rid,*res))
        d[split]=dict(rows=len(kept),families=families,shapes=shapes,exclusions=c,
                      seal=sha256(json.dumps(kept,separators=(",",":")).encode()).hexdigest())
    return dict(admitted=d["train"]["rows"]>=45 and d["test"]["rows"]>=20
                and all(d["test"]["shapes"][z]>=6 for z in ("branch","chain")),
                splits=d,source_sha256=SHA,reference_sha256=pins)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,inspect(a))
