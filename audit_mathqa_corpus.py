"""Audit only MathQA train simple visible-quantity exact programs; no training."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from audit_aggregate_width import Deny,key
from audit_blind_arithmetic import previous
from audit_tree_scope import NotTree,to_tree
from learned_gsm_baseline import tokens
from learned_trace_planner import MENTIONS,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE


PIN="7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a"
OPTS=re.compile(r"(?:^|,)[ ]*([a-e])\s*\)")
EXP=re.compile(r"(add|subtract|multiply|divide)\((n\d{1,2}|#\d{1,2}),(n\d{1,2}|#\d{1,2})\)")
MAP={"add":(0,add),"subtract":(1,sub),"multiply":(2,mul),"divide":(3,truediv)}


def choice(text,correct):
    tags=list(OPTS.finditer(text))
    if len(tags)!=5 or [m[1] for m in tags]!=list("abcde") or correct not in "abcde":
        raise ValueError("options_format")
    values=[text[m.end():tags[i+1].start() if i<4 else len(text)].strip()
            for i,m in enumerate(tags)]
    pick=values["abcde".index(correct)]
    if not re.fullmatch(r"\d{1,8}",pick):
        raise ValueError("not_bare_integer_answer")
    if values.count(pick)!=1:
        raise ValueError("duplicate_answer_choice")
    return F(pick)


def extract_formula(line,numbers,slots):
    chunks=line.strip().rstrip("|").split("|")
    if not 2<=len(chunks)<=8: raise ValueError("too_short_or_long")
    registers=[]
    prog=[]
    for i,part in enumerate(chunks):
        match=EXP.fullmatch(part)
        if not match:
            raise ValueError("implicit_constant_or_operation_out_of_scope")
        def at(t):
            j=int(t[1:])
            if t[0]=="n" and j<len(numbers):
                return numbers[j],slots[j]
            if t[0]=="#" and j<i:
                return registers[j],CORE+j
            raise ValueError("bad_operand_reference")
        g,l,r=match.groups()
        a,ai=at(l)
        b,bi=at(r)
        op,f=MAP[g]
        if op==3 and not 1<=b<=100: raise ValueError("division_out_of_scope")
        y=f(a,b)
        if y.denominator!=1 or not 0<=y<10**8: raise ValueError("register_out_of_scope")
        registers.append(y)
        prog.append((op,(ai,),(bi,)))
    return registers[-1],prog


def candidate(row):
    q=row["Problem"].strip()
    if not q.endswith("?") or not 10<=len(tokens(q))<WORDS:
        raise ValueError("not_in_scope_text")
    raw=mentions(q)
    visible=mentions(q,words=True)
    nums=[n for _,n in raw]
    if not 2<=len(nums)<=len(visible)<=MENTIONS or any(n.denominator!=1 or not 0<=n<10**8 for n in nums):
        raise ValueError("explicit_quantity_scope")
    idx={s:i for i,(s,_) in enumerate(visible)}
    final=choice(row["options"],row["correct"])
    pred,plan=extract_formula(row["linear_formula"],nums,[idx[s] for s,_ in raw])
    if final!=pred: raise ValueError("annotation_or_number_mapping_mismatch")
    t=to_tree(plan,len(visible))
    return q,int(final),t


def run(a):
    t0=perf_counter()
    source=a.archive
    h=sha256(source.read_bytes()).hexdigest()
    if h!=PIN: raise ValueError("archive differs from pinned MathQA release")
    with ZipFile(source) as z:
        path=z.getinfo("train.json")
        if path.file_size>25_000_000: raise ValueError("oversized train member")
        corpus=json.loads(z.read(path))
    if len(corpus)!=29837: raise ValueError("incorrect train split")
    known=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    prior=len(known.exact)
    counts=Counter();cat=Counter();lead=Counter();kept=[];examples=[]
    for i,row in enumerate(corpus):
        try:
            q,y,tree=candidate(row)
        except (ValueError,ArithmeticError,NotTree) as exc:
            counts[exc.args[0]]+=1
            continue
        s=key(q)
        why=known.reason(s)
        if why:
            counts[why]+=1
            continue
        known.add(s);cat[row["category"]]+=1;lead[tree[1]]+=1
        kept.append(i)
        if a.private_out is not None:
            examples.append(dict(source_id=i,question=q,reference=y,tree=tree))
    if a.private_out is not None:
        tmp=a.private_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(examples,indent=2)+"\n");tmp.replace(a.private_out)
    return dict(source="MathQA authors' archive",archive_sha256=h,rows=len(corpus),prior_keys=prior,
                machine_eligible=len(kept),candidates_sha256=sha256(json.dumps(kept,separators=(",",":")).encode()).hexdigest(),
                rejected=counts,accepted_category=cat,accepted_root_operator=lead,
                wall_seconds=perf_counter()-t0,quality_status="arithmetic and index provenance only; no semantic approval")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","archive"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    p.add_argument("--private-out",type=Path)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
