"""Pinned AQuA train-only screen; never treat a matching option as semantic proof."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time
from zipfile import ZipFile

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import previous
from audit_mathqa_corpus import PIN as MATHQA_PIN
from learned_gsm_baseline import tokens
from learned_trace_planner import MENTIONS,WORDS
from neural_trace_corpus import annotation,mentions
from train_constant_planner import CORE


COMMIT="26b64ed1f22208c6742f47df547dfd65088ec30d"
HASH={"train":"35b70c7cb1660c34d302bb932dfd3656ce3d05e8c982c797767fec31d7d1e0ba",
      "dev":"4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5",
      "test":"de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c"}
N={"train":97467,"dev":254,"test":254}
FULL=re.compile(r'\s*([0-9.(),+*/\- ]+)\s*=\s*([0-9.,\-]+)\s*')
QUANT_GUARD=re.compile(r"%|[\d]\s*:\s*[\d]|\b(?:percent|percentage)\b",re.I)


def load(split,base):
    p=base/f"AQuA-{COMMIT[:7]}-{split}.jsonl"
    raw=p.read_bytes()
    if sha256(raw).hexdigest()!=HASH[split]:raise ValueError("unexpected AQuA archive")
    x=[json.loads(b) for b in raw.splitlines()]
    if len(x)!=N[split]:raise ValueError("unexpected AQuA split size")
    return x


def check(q):
    if (not q.endswith("?") or not 12<=len(tokens(q))<WORDS or QUANT_GUARD.search(q) or
            any(c in q for c in ("\x00","_",">","<"))):
        raise ValueError("question_not_closed_integer_scope")
    observed=mentions(q,words=True)
    if not 2<=len(observed)<=MENTIONS:raise ValueError("not_2_to_18_visible_quantities")
    return observed


def verify(row,obs):
    labels=row["options"]; correct=row["correct"]; rationale=row["rationale"]
    option=re.compile(r"([A-E])\)\s*(.*?)\s*$")
    m=[option.fullmatch(x) for x in labels]
    if len(m)!=5 or any(x is None for x in m) or [x[1] for x in m]!=list("ABCDE") or correct not in list("ABCDE"):
        raise ValueError("unknown_option_form")
    selected=m["ABCDE".index(correct)][2]
    if not re.fullmatch(r"(?:\d{1,8}|\d{1,3}(?:,\d{3}){1,2})",selected):
        raise ValueError("nonliteral_or_noninteger_label")
    answer=int(selected.replace(",",""))
    if sum(x[2].replace(",","")==str(answer) for x in m)!=1:raise ValueError("duplicate_label")
    if QUANT_GUARD.search(rationale):raise ValueError("rationale_has_units_or_percent")
    expressions=[]
    for line in rationale.splitlines():
        if "=" not in line:continue
        raw=line.strip().rstrip(". ").replace("×","*").replace("÷","/").replace("−","-")
        raw=re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)","*",raw)
        # Take only a literal expression after an explicit separator; disallow
        # named variables, chains or subexpressions extracted from prose.
        if ":" in raw:
            left,right=raw.rsplit(":",1)
            if "=" in left or any(c.isdigit() for c in left):raise ValueError("not_atomic_equality_lines")
            raw=right.strip()
        p=FULL.fullmatch(raw)
        if p is None or not any(c in p[1] for c in "+-*/"):raise ValueError("not_atomic_equality_lines")
        expressions.append(f"<<{p[1].strip()}={p[2]}>>")
    if not 1<=len(expressions)<=4:raise ValueError("no_1_to_4_explicit_equalities")
    try:_,trace=annotation(row["question"],"\n".join(expressions)+"\n#### "+str(answer),word_numbers=True)
    except ValueError as ex:raise ValueError("annotation:"+str(ex)) from None
    if not 1<=len(trace)<=4 or any(x.result.denominator!=1 or not 0<=x.result<10**8 for x in trace):raise ValueError("neural_executor_scope")
    if any(len(x.left_slots)!=1 or len(x.right_slots)!=1 for x in trace):raise ValueError("ambiguous_operand_provenance")
    def idx(i):return i if i<len(obs) else CORE+i-len(obs)
    plan=[dict(op=x.op,left=idx(x.left_slots[0]),right=idx(x.right_slots[0]),result=int(x.result)) for x in trace]
    used={x[k] for x in plan for k in ("left","right") if x[k]<CORE}
    if len(used)<2:raise ValueError("fewer_than_two_grounded_quantities")
    return dict(answer=answer,plan=plan,steps=len(plan),root=plan[-1]["op"])


def all_reference_questions(a):
    yield from previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs)
    for path in a.sealed:
        z=json.loads(path.read_text())
        if not isinstance(z,list):raise ValueError("wrong overlap panel")
        for r in z:
            if isinstance(r,dict):yield r["question"]
            else:
                yield from (r[1]+" "+v[0] for v in r[2:])


def run(a):
    t,cpu=perf_counter(),process_time()
    allowed=Deny(all_reference_questions(a))
    private_count=len(allowed.exact)
    known=set()
    if sha256(a.mathqa.read_bytes()).hexdigest()!=MATHQA_PIN:raise ValueError("unexpected MathQA extent")
    with ZipFile(a.mathqa) as z:
        for split in ("train","dev","test"):
            known.update(key(r["Problem"]) for r in json.load(z.open(split+".json")))
    known.update(key(r["question"]) for split in ("dev","test") for r in load(split,a.source))
    rows=load("train",a.source)
    order=sorted(range(len(rows)),key=lambda i:sha256(f"aqua-proof-screen-v1:{i}".encode()).digest())[:a.sample]
    counts=Counter();strata=defaultdict(list);families=set()
    for i in order:
        r=rows[i];q=r["question"];family=key(q)
        if family in families:
            counts["duplicate_train_family"]+=1;continue
        families.add(family)
        if family in known:
            counts["matches_aqua_holdout_or_mathqa"]+=1;continue
        try:hit=verify(r,check(q))
        except ValueError as ex:
            counts[str(ex)]+=1;continue
        why=allowed.reason(family)
        if why:
            counts["prior_"+why]+=1;continue
        allowed.add(family)
        strata[f'{hit["steps"]}:{hit["root"]}'].append(dict(source_row=i,question=q,**hit))
    sample=[]
    while len(sample)<24 and any(strata.values()):
        for k in sorted(strata):
            if strata[k] and len(sample)<24:
                sample.append(strata[k].pop(0))
    kept=Counter(f'{r["steps"]}:{r["root"]}' for r in sample)
    result=dict(revision=COMMIT,sources_sha256=HASH,preflight_sample=a.sample,
         prior_index_count=private_count,eligible_before_human_review=sum(len(x) for x in strata.values())+len(sample),
         selected=len(sample),strata=kept,rejected=counts,
         blind_review_worthwhile=len(sample)>=12 and len(kept)>=3,status="SCREEN_ONLY_NOT_TRAIN_READY",
         scope="private exact arithmetic labels; no claims of meaning or near-dupes outside checked panels",
         wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    answers=[dict(id=f"a{i:02d}",**x) for i,x in enumerate(sample)]
    blind=[dict(id=x["id"],question=x["question"]) for x in answers]
    for dest,doc,tag in ((a.private,answers,"packet_sha256"),(a.blind,blind,"blind_sha256")):
        data=(json.dumps(doc,ensure_ascii=False,indent=2)+"\n").encode()
        if dest.exists() and dest.read_bytes()!=data:raise FileExistsError("screen packet already frozen with different contents")
        if not dest.exists():
            temp=dest.with_suffix(".tmp");temp.write_bytes(data);temp.replace(dest)
        result[tag]=sha256(data).hexdigest()
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","source","mathqa","private","blind"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",type=Path,nargs=3,required=True)
    p.add_argument("--sealed",nargs="+",type=Path,required=True)
    p.add_argument("--sample",type=int,default=8192)
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    if not 1<=a.sample<=8192:p.error("bounded review probe")
    print(json.dumps(run(a),indent=2,allow_nan=False))
