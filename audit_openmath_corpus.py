"""Audit bounded published data for exact train-only plan extraction; do not train."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import expression,previous
from neural_trace_corpus import Unresolved,annotation,mentions


NUMBER=r"-?\d{1,10}(?:\.\d{1,8})?"
FRACTION=re.compile(r"\\(?:d?frac)\{(\d{1,8})\}\{(\d{1,8})\}")
CALC=re.compile(r"(?<!\\)\$\$([^$]{1,180})\$\$|(?<![\\$])\$([^$\n]{1,180})\$(?!\$)|\\\[([^\[\]]{1,180})\\\]|\\\(([^\n]{1,180}?)\\\)")
BOX=re.compile(r"\\boxed\{("+NUMBER+r")\}")


def fragments(solution):
    for groups in CALC.findall(solution):
        span=next(x for x in groups if x).strip()
        span=span.replace(r"\times","*").replace(r"\cdot","*").replace(r"\div","/")
        span=span.replace(r"\left","").replace(r"\right","").replace(",","")
        span=FRACTION.sub(r"(\1/\2)",span)
        if "=" not in span:
            continue
        parts=[x.strip() for x in span.split("=")]
        if any(not re.fullmatch(r"[\d.()+*/ -]{1,130}",t) for t in parts) or not re.fullmatch(NUMBER,parts[-1]):
            continue
        try:
            values=[Fraction(x) if re.fullmatch(NUMBER,x) else expression(x)[0] for x in parts]
        except (ArithmeticError,ValueError,SyntaxError,OverflowError):
            raise Unresolved("invalid_equation")
        if len(set(values))!=1:
            raise Unresolved("invalid_equation")
        if not re.fullmatch(NUMBER,parts[0]):
            yield parts[0],parts[-1]


def candidate(row):
    q=row["problem"].strip()
    text=row["generated_solution"]
    value=row["expected_answer"].strip().replace(",","")
    if not re.fullmatch(r"\d{1,8}",value):
        raise Unresolved("not_integer")
    visible=[v for _,v in mentions(q,words=True)]
    if not 3<=len(visible)<=16 or len(q)>720 or len(text)>12000 or any(v.denominator!=1 for v in visible):
        raise Unresolved("input_scope")
    if not q.endswith("?") or len(q.split())<12:
        raise Unresolved("not_word_problem")
    boxes=BOX.findall(text)
    if len(boxes)!=1 or Fraction(boxes[0])!=Fraction(value):
        raise Unresolved("unverified_model_final")
    chain=list(dict.fromkeys(fragments(text)))
    if not 2<=len(chain)<=9:
        raise Unresolved("insufficient_delimited_steps")
    serialized=" ".join(f"<<{x}={y}>>" for x,y in chain)+f"\n#### {value}"
    _,path=annotation(q,serialized,word_numbers=True)
    if not 2<=len(path)<=8 or any(t.result.denominator!=1 or not 0<=t.result<10**8 for t in path):
        raise Unresolved("unsupported_registers")
    return q,value,serialized


def run(a):
    repository=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    original_count=len(repository.exact)
    counts=Counter()
    pages=[]
    kept=[]
    seen=set()
    for file in a.pages:
        raw=file.read_bytes()
        if len(raw)>1200000: raise ValueError("oversized page")
        d=json.loads(raw)
        numbers=[r["row_idx"] for r in d["rows"]]
        if d["partial"] or len(numbers)!=100 or numbers!=list(range(numbers[0],numbers[0]+100)) or seen.intersection(numbers):
            raise ValueError("unexpected or overlapping dataset page")
        seen.update(numbers)
        pages.append(dict(offset=numbers[0],n=len(numbers),sha256=sha256(raw).hexdigest()))
        for item in d["rows"]:
            row=item["row"]
            t=row["problem_source"]
            counts[t]+=1
            if t!="augmented_gsm8k":
                continue
            try:
                q,y,trace=candidate(row)
            except Unresolved as e:
                counts[e.args[0]]+=1
                continue
            tag=key(q)
            reason=repository.reason(tag)
            if reason:
                counts["excluded_"+reason]+=1
                continue
            repository.add(tag)
            kept.append(dict(source_id=item["row_idx"],question=q,expected_answer=y,strict_annotation=trace))
    if a.private_out is not None:
        tmp=a.private_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(kept,indent=2,allow_nan=False)+"\n")
        tmp.replace(a.private_out)
    return dict(source="nvidia/OpenMathInstruct-2",config="default",split="train_1M",
                pages=pages,counts=counts,prior_unique_keys=original_count,
                accepted_machine_only=len(kept),
                accepted_source_ids=[x["source_id"] for x in kept],
                scope="machine-checked equations only: semantics require independent review; not approved for training")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    p.add_argument("--pages",nargs="+",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--private-out",type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
