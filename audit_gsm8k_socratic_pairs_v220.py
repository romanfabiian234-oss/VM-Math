"""Mixed-provenance author solution vs generated subgoal alignment; diagnostics only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from operator import add,sub,mul
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,norm,context
from experiment_queue import atomic
PIN={"train":("17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465","153d86551187cfd64ef7afb59bfd0ef75cea3ae9388e7ad31e43920b6dd77872"),
     "test":("3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14","c96673362fa7a699f4836a9b6474a067448f95fe58064727501ee63ba4c3fdb6")}
EQ=re.compile(r"<<\s*(\d+)\s*([+*\-])\s*(\d+)\s*=\s*(\d+)\s*>>")
MARKS=re.compile(r"<<([^<>]+)>>")
OPS={"+":add,"-":sub,"*":mul}
def load(file,sha):
    raw=file.read_bytes();assert sha256(raw).hexdigest()==sha
    return [json.loads(x) for x in raw.splitlines() if x]
def inspect(a):
    result={};fit=set()
    for split,num in (("train",7473),("test",1319)):
        raw,aug=(load(getattr(a,k+"_"+split),v) for k,v in zip(("raw","socratic"),PIN[split]))
        assert len(raw)==len(aug)==num
        baseline={x["question"]:x["answer"] for x in raw}
        c=Counter();fam=Counter();got=[];seen=set()
        for i,r in enumerate(aug):
            p=r["question"];truth=baseline.get(p)
            if not truth: c["original_question_unmatched"]+=1;continue
            lines=r["answer"].strip().splitlines()
            if (len(lines)!=3 or lines[0].count("**")!=1 or lines[1].count("**")!=1
                    or not re.fullmatch(r"####\s*\d+",lines[-1])):
                c["not_two_distinct_annotated_steps"]+=1;continue
            q1,x1=map(str.strip,lines[0].split("**"));q2,x2=map(str.strip,lines[1].split("**"))
            eq=(EQ.search(x1),EQ.search(x2));origin=MARKS.findall(truth)
            if not all(eq) or len(origin)!=2 or [m.group(0)[2:-2] for m in eq]!=origin:
                c["underlying_author_steps_not_exact"]+=1;continue
            b,q=context(p)
            if (not b or not q.endswith("?") or not q1.endswith("?") or norm(q2)!=norm(q)
                 or norm(q1)==norm(q) or re.search(r"\d|[=+*%$]",q1) or len(q1.split())<4 or len(q1.split())>28):
                c["not_separated_clean_distinct_subgoal"]+=1;continue
            v=[m.group() for m in NUMBER.finditer(b)]
            if len(v)!=3 or len(set(v))!=3 or any(not x.isdigit() for x in v):
                c["not_three_distinct_context_values"]+=1;continue
            v=list(map(int,v))
            x,op,y,z=eq[0].groups();u,oq,w,k=eq[1].groups()
            x,y,z,u,w,k=map(int,(x,y,z,u,w,k))
            if (not x!=y or x not in v or y not in v or z in v or z not in (u,w)
                    or (u==w) or not all(0<=e<=127 for e in (*v,z,k))
                    or set(v)-{x,y}!={u if w==z else w} or z==k):
                c["not_unique_grounded_chain"]+=1;continue
            if OPS[op](x,y)!=z or OPS[oq](u,w)!=k or int(lines[-1][4:].strip())!=k:
                c["bad_replay"]+=1;continue
            signature=norm(b)
            if signature in seen or (split=="test" and signature in fit):
                c["context_duplicate"]+=1;continue
            seen.add(signature);fam[op+oq]+=1
            got.append((i,sha256(norm(p).encode()).hexdigest(),sha256(norm(q1).encode()).hexdigest(),op+oq))
        if split=="train":fit=seen
        result[split]=dict(groups=len(got),families=fam,rejections=c,
                           seal=sha256(json.dumps(got).encode()).hexdigest())
    return dict(diagnostic_admitted=result["test"]["groups"]>=25 and sum(v>=3 for v in result["test"]["families"].values())>=4,
                natural_promotion_admitted=False,scope=result,pins=PIN)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("raw-train","raw-test","socratic-train","socratic-test","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,inspect(a))
