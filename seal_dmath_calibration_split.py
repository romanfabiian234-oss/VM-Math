"""Pre-seal disjoint DMath calibration/development corpora, without running any model."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from audit_dmath_fraction_scope import amount_mentions,check,expression,norm,skeleton,source
from seal_dmath_integer_packet import atomic

RULE="dmath-integer-structural-calibration-v1"


def features(txt):
    z=skeleton(txt)
    w=z.split()
    return z,set(zip(w,w[1:],w[2:],w[3:])),set(w)


class Exclusions:
    def __init__(self, texts):
        self.known=[]
        self.index=defaultdict(list)
        self.exact=set()
        for s in texts:self.add(s)

    def add(self,txt):
        sk,quad,word=features(txt)
        if sk in self.exact:return
        self.exact.add(sk)
        i=len(self.known);self.known.append((quad,word))
        for g in quad:self.index[g].append(i)

    def reason(self,txt):
        sk,q,w=features(txt)
        if sk in self.exact:return "same_normalized"
        linked=set()
        for g in q:linked.update(self.index.get(g,()))
        for i in linked:
            ov,ow=self.known[i]
            if len(q&ov)>=4 and 5*len(q&ov)>=3*len(q|ov):return "near_4_gram"
            if len(q&ov)>=2 and 4*len(w&ow)>=3*len(w|ow):return "near_words"
        return None


def run(d):
    f=source(d.source,"train");test=source(d.source,"test")
    old=json.loads(d.old_questions.read_text())
    im=json.loads(d.old_im.read_text())
    old_key=json.loads(d.old_map.read_text())
    deny=Exclusions([q["question_en"] for q in test.values()]+[q["question"] for q in old]+[q["story"]+" "+q["question"] for q in im])
    sig={tuple(sorted(v["mentions"])) for v in old_key.values()}
    skip_id={v["source_id"] for v in old_key.values()}
    all_valid=[]
    for key,row in sorted(f.items(),key=lambda p:sha256((RULE+"-rows"+p[0]).encode()).hexdigest()):
        failure,c=check(row)
        if key in skip_id or c is None or c[1]!="integer":continue
        question=row["question_en"]
        if not 10<=len(skeleton(question).split())<=50 or deny.reason(question):continue
        numbers=[str(n) for _,n in amount_mentions(question)]
        shape=tuple(sorted(numbers))
        if shape in sig:continue
        sig.add(shape);deny.add(question)
        op,a,b=expression(row["solution_abst_en"],set())
        all_valid.append(dict(source_id=key,question=question,op=op,operands=[str(a),str(b)],
                              mentions=numbers,value=str(Fraction(norm(row["answer_en"]).strip()))))
    splits={}
    for op in ("ADD","SUB"):
        rows=[r for r in all_valid if r["op"]==op]
        splits[op]=len(rows)
    if min(splits.values())<20:
        return dict(status="INSUFFICIENT_DISJOINT_CANDIDATES",eligible_after_all_overlap_checks=splits,
                    required_per_operation=20,planned_private_pack_count=40,algorithm=RULE,
                    split_created=False,fit_performed=False)
    chosen=[]
    for op in ("ADD","SUB"):
        rows=[r for r in all_valid if r["op"]==op]
        n=min(10,len(rows)//2)
        chosen.extend([r|{"split":"never_fit_hold"} for r in rows[:n]])
        chosen.extend([r|{"split":"calibration_only"} for r in rows[n:2*n]])
    chosen.sort(key=lambda t:sha256((RULE+"-blind"+t["source_id"]).encode()).hexdigest())
    x=[];y={}
    for i,r in enumerate(chosen):
        id=f"P{i+1:02d}"
        x.append(dict(id=id,question=r["question"]))
        y[id]={k:v for k,v in r.items() if k!="question"}
    d.output.mkdir(parents=True,exist_ok=True)
    return dict(status="SEALED_NOT_REVIEWED",n=len(x),questions_sha256=atomic(d.output/"questions.private.json",x),
                map_sha256=atomic(d.output/"map.private.json",y),eligible_after_all_overlap_checks=splits,
                reviewed=False,exact_pair_exclusion_from_previous=True,algorithm=RULE,
                splits={"never_fit_hold":20,"calibration_only":20})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--old-questions",type=Path,required=True)
    p.add_argument("--old-map",type=Path,required=True);p.add_argument("--old-im",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a),indent=2,allow_nan=False))
