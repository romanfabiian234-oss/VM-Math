"""Audit alignment of natural explanation fragments to checked GSM8K TRAIN steps."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from learned_gsm_baseline import read,separate,tokens
from neural_trace_corpus import Unresolved,annotation
from train_constant_planner import prepare

CALC=re.compile(r"<<([^<>]{1,140})>>")
WORDS=re.compile(r"^[a-z]{3,}$")
OPS={ast.Add:"add",ast.Sub:"sub",ast.Mult:"mul",ast.Div:"div"}
STOP=set("the and she her him who they their them our your his are have has had for this that those these "
         "with was were will each but from after before of out than just also total many much some number "
         "then because about used uses use using now gets get got there when all take takes still".split())


def operator_in(mark):
    raw=mark.split("=",1)[0].replace(",","").strip()
    try:
        node=ast.parse(raw,mode="eval").body
    except SyntaxError:
        return None
    if type(node) is not ast.BinOp or type(node.op) not in OPS:
        return None
    if any(type(leaf) not in (ast.Constant,ast.UnaryOp) for leaf in (node.left,node.right)):
        return None
    return OPS[type(node.op)]


def keywords(question,work,mark,prev,nxt):
    before=work[prev:mark.start()].split("\n")[-1]
    after=work[mark.end():nxt].split("\n")[0]
    # Local rationale words must also be found verbatim in the question.
    # This removes unsupported new entities and equation/answer tokens.
    witnessed=set(tokens(question))
    return {w for w in tokens(before+" "+after) if WORDS.fullmatch(w) and w in witnessed and w not in STOP}


def aligned(row,constants):
    text=row["question"]
    ans=row["answer"]
    work,_=separate(ans)
    marks=list(CALC.finditer(work))
    try:
        _,steps=annotation(text,ans,word_numbers=True,constants=constants)
    except Unresolved:
        return None,"invalid_trace"
    if len(marks)!=len(steps) or any(operator_in(m[1])!=s.op for m,s in zip(marks,steps,strict=True)):
        return None,"not_atomic_aligned"
    labels=[]
    for j,m in enumerate(marks):
        prev=marks[j-1].end() if j else 0
        nxt=marks[j+1].start() if j+1<len(marks) else len(work)
        labels.append(keywords(text,work,m,prev,nxt))
    return labels,None


def run(root):
    t=perf_counter()
    q=read(root,"train")
    _,const,_,ids=prepare(root,include_source_ids=True)
    result={}
    train_words=Counter()
    id_groups=ids["enhanced"]
    assert not set(id_groups["train"]).intersection(id_groups["held"])
    for part,keys in id_groups.items():
        d=Counter(rows=len(keys))
        for i in keys:
            layers,reason=aligned(q[i],const)
            if reason:
                d[reason]+=1
                continue
            d["aligned_rows"]+=1
            d["aligned_steps"]+=len(layers)
            d["rows_with_grounded_targets"]+=int(any(layers))
            d["grounded_steps"]+=sum(map(bool,layers))
            d["grounded_intermediate_steps"]+=sum(map(bool,layers[1:]))
            d["keyword_assignments"]+=sum(map(len,layers))
            if part=="train":
                for words in layers:
                    train_words.update(words)
        result[part]=dict(d)
    return dict(source_sha256=sha256((root/"train.jsonl").read_bytes()).hexdigest(),results=result,
                train_distinct_grounded_words=len(train_words),train_grounded_words_at_least_5=sum(n>=5 for n in train_words.values()),
                wall_seconds=perf_counter()-t,
                note="Arithmetic provenance and source vocabulary only; no training, human semantic audit or benchmark test.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm_train_dir",type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    print(json.dumps(run(a.gsm_train_dir),indent=2,sort_keys=True))
