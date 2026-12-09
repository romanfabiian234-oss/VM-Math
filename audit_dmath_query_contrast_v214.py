"""Find independent same-facts differing author questions without model inference."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from audit_dmath_closed_plans_v212 import scope
from audit_cogcomp_subtraction_v199 import norm,body_sig,context
from audit_grounded_dag_v79 import tree
from experiment_queue import atomic

def content_key(text):
    return tuple(re.findall(r"[a-z]+|\d+(?:\.\d+)?",text.lower()))
def check(a):
    r,ds=scope(a,include_rows=True)
    assert r["admitted"]
    oldb=set()
    for x in json.loads(a.train.read_bytes()).values():
        b,q=context(x["question_en"])
        k=body_sig(b)
        if k:oldb.add(k)
    counts=Counter();buckets=defaultdict(list)
    for rid,text,nums,plan,trace,fam in ds["test"]:
        b,q=context(text)
        if not b or not q.strip().endswith("?"):
            counts["no_separate_interrogative"]+=1;continue
        if body_sig(b) in oldb:
            counts["training_body_overlap"]+=1;continue
        buckets[(content_key(b),tuple(nums))].append((rid,norm(q),tree(plan),trace[-1],fam))
    eligible=[];fams=Counter()
    repeat=0
    for vs in buckets.values():
        if len(vs)>1:repeat+=1
        for x,y in combinations(vs,2):
            if x[1]!=y[1] and x[2]!=y[2] and x[3]!=y[3]:
                k="↔".join(sorted((x[-1],y[-1])))
                fams[k]+=1;eligible.append((x[0],y[0],k))
                break
    return dict(admitted=len(eligible)>=15 and sum(v>=3 for v in fams.values())>=3,
                source_rows=len(ds["test"]),retained_contexts=len(buckets),repeated_contexts=repeat,
                contrast_groups=len(eligible),families=fams,rejections=counts,
                author_seals={k:v["seal"] for k,v in r["splits"].items()},
                seal=sha256(json.dumps(eligible).encode()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("train","test","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,check(a))
