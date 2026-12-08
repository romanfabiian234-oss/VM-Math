"""Audit stronger, numeric-anchored rationale labels from original GSM8K TRAIN."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from random import Random
from time import perf_counter

from audit_authentic_step_language import CALC,WORDS,STOP,operator_in
from learned_gsm_baseline import read,separate,tokens
from neural_trace_corpus import Unresolved,annotation
from train_constant_planner import prepare

TOKEN=re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?|[^\w\s]",re.I)
EDGE={".","!","?",";",":","<",">"}
DULL=set("further different available currently remaining finally current amount quantity far same still rest left "
         "start initial answer last finished altogether overall particular previously goes continue".split())
WINDOW=4
SAMPLE=24
MIN_ROWS=300
REVIEW_SEED=190883


def neighbors(text,span):
    a,b=span
    parts=list(TOKEN.finditer(text))
    found=[i for i,m in enumerate(parts) if m.start()<b and a<m.end()]
    if not found:
        return set()
    lo,hi=min(found),max(found)
    out=set()
    for side,edge in ((-1,lo),(1,hi)):
        for offset in range(1,WINDOW+1):
            k=edge+side*offset
            if not 0<=k<len(parts):
                break
            w=parts[k].group(0).lower()
            if w in EDGE or w[:1].isdigit():
                break
            if WORDS.fullmatch(w) and w not in STOP and w not in DULL:
                out.add(w)
    return out


def adjacency(work,marks,j):
    # Restrict suffix to words after this calculation on the same line.
    # The next leading rationale belongs to the next calculator occurrence.
    mark=marks[j]
    prev=marks[j-1].end() if j else 0
    nxt=marks[j+1].start() if j+1<len(marks) else len(work)
    before=work[prev:mark.start()].split("\n")[-1].rsplit(". ",1)[-1]
    suffix=re.split(r"[\n;.!?]",work[mark.end():nxt],maxsplit=1)[0]
    return {w for w in tokens(before+" "+suffix) if WORDS.fullmatch(w) and w not in STOP and w not in DULL}


def selected_slots(step,n,c):
    out=set()
    for slot in (step.left_slots,step.right_slots):
        visible={i for i in slot if i<n}
        # Generic built-in constants may duplicate a visible numeral (2, 60);
        # alternatives attached to a prior result are a genuine ambiguity.
        if len(visible)>1 or visible and any(i>=n+c for i in slot):
            return None
        out.update(visible)
    return out


def pairs_for(row,constants):
    question=row["question"]
    work,_=separate(row["answer"])
    marks=list(CALC.finditer(work))
    try:
        spans,trace=annotation(question,row["answer"],word_numbers=True,constants=constants)
    except Unresolved:
        return []
    if len(marks)!=len(trace) or any(operator_in(m[1])!=s.op for m,s in zip(marks,trace,strict=True)):
        return []
    contexts=[neighbors(question,s) for s in spans]
    assigned=[]
    witnesses=[]
    for j,step in enumerate(trace):
        slots=selected_slots(step,len(spans),len(constants))
        if not slots:
            assigned.append(set());witnesses.append(set())
            continue
        close=set().union(*(contexts[i] for i in slots))
        irrelevant=set().union(*(contexts[i] for i in range(len(spans)) if i not in slots))
        unique=close-irrelevant
        witnesses.append(unique)
        assigned.append(unique&adjacency(work,marks,j))
    pairs=[]
    for j in range(1,len(trace)):
        positive=assigned[j]-witnesses[j-1]
        decoy=assigned[j-1]-witnesses[j]
        if positive and decoy:
            pairs.append(dict(exact_step=j+1,operator=trace[j].op,
                              candidate_positive=sorted(positive),candidate_decoy=sorted(decoy)))
    return pairs


def audit(gsm,review_path,old):
    start=perf_counter()
    raw=read(gsm,"train")
    _,c,_,ids=prepare(gsm,include_source_ids=True)
    training=ids["enhanced"]["train"]
    ids_excluded={r["source_index"] for r in json.loads(old.read_text())} if old else set()
    choices=[]
    per_op=Counter()
    coverage=0
    for i in training:
        row=raw[i]
        options=pairs_for(row,c)
        coverage+=bool(options)
        for option in options:
            per_op[option["operator"]]+=1
            if i not in ids_excluded:
                choices.append(dict(source_index=i,question=row["question"],worked_explanation=row["answer"],**option))
    rng=Random(REVIEW_SEED)
    rng.shuffle(choices)
    used=set();review=[]
    for q in choices:
        if q["source_index"] in used:
            continue
        used.add(q["source_index"])
        review.append(q)
        if len(review)==SAMPLE:
            break
    b=(json.dumps(review,indent=2,sort_keys=True)+"\n").encode()
    if review_path.exists() and review_path.read_bytes()!=b:
        raise FileExistsError(review_path)
    review_path.write_bytes(b)
    return dict(rows=len(training),candidate_sources=coverage,candidate_steps=sum(per_op.values()),
                by_operation=per_op,source_sha256=sha256((gsm/"train.jsonl").read_bytes()).hexdigest(),
                held_used_as_labels=False,window_tokens=WINDOW,review_sample_count=len(review),
                review_sample_sha256=sha256(b).hexdigest(),review_excludes_prior_ids=len(ids_excluded),
                minimum_source_rows=MIN_ROWS,passes_coverage_gate=coverage>=MIN_ROWS,
                independent_quality_gate=dict(minimum_clear=18,maximum_wrong=2,sample_required=SAMPLE),
                notes="Weak training labels only; no synthetic examples, benchmark outcomes, or new model inference.",
                seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    p.add_argument("review",type=Path)
    p.add_argument("--exclude-reviewed",type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    print(json.dumps(audit(a.gsm,a.review,a.exclude_reviewed),indent=2,sort_keys=True))
