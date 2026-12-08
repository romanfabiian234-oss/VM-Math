"""Frozen multi-operation CogComp Aggregate panel, with aggregate-only output."""
import argparse
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from asdiv_candidates import read as read_asdiv
from audit_asdiv_neural import PIN as ASDIV_PIN
from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source as read_svamp
from expression_eval import Unsupported,execute,parse
from learned_division_selector import Ranker
from learned_gsm_baseline import read as read_gsm,tokens
from neural_paired_metrics import paired_changes
from neural_trace_corpus import LITERAL

PIN="a1fdbc08df5afe418ab0d72b530114712f20e73ed5a8ac9c4f5c3147e3272a25"
PANEL_PIN="f8619f1d9da7ea9202de9fea6cec02292a193aa876637602f1d489a8c73dc006"
WORDISH=re.compile(r"^[a-z]+$")
POINT_ZERO=re.compile(r"(?<![\d.])(\d+)\.0+(?![\d.])")


def key(text):
    return tuple(t for t in tokens(LITERAL.sub(" zxqnum ",text)) if WORDISH.fullmatch(t))


def shingles(seq):
    return set(zip(seq,seq[1:],seq[2:],seq[3:]))


class Deny:
    """Fixed near-copy threshold; no question is used to train a model."""
    def __init__(self,rows):
        self.exact=set()
        self.index=defaultdict(list)
        self.lengths=[]
        for row in rows:
            self.add(key(row))

    def add(self,seq):
        if seq in self.exact:
            return
        self.exact.add(seq)
        grams=shingles(seq)
        i=len(self.lengths)
        self.lengths.append(len(grams))
        for g in grams:
            self.index[g].append(i)

    def reason(self,seq):
        if seq in self.exact:
            return "exact_fingerprint"
        seen=Counter()
        grams=shingles(seq)
        for g in grams:
            seen.update(self.index.get(g,()))
        for i,k in seen.items():
            if k>=4 and 5*k>=4*(len(grams)+self.lengths[i]-k):
                return "near_four_gram"
        return None


def panel(aggregate,gsm,svamp,asdiv):
    raw=aggregate.read_bytes()
    if len(raw)>650000 or sha256(raw).hexdigest()!=PIN:
        raise ValueError("unverified original Aggregate file")
    docs=json.loads(raw,parse_float=Decimal)
    if not isinstance(docs,list) or len(docs)!=1492:
        raise ValueError("unexpected public source shape")
    previous=[x["question"] for tag in ("train","test") for x in read_gsm(gsm,tag)]
    previous.extend(r["Body"]+" "+r["Question"] for r in read_svamp(svamp))
    previous.extend(b+" "+q for b,q,_,_ in read_asdiv(asdiv,ASDIV_PIN))
    other=Deny(previous)
    unique=Deny(())
    seen=set()
    counts=Counter()
    rows=[]
    for record in docs:
        i,q,eq,av=(record[k] for k in ("iIndex","sQuestion","lEquations","lSolutions"))
        if type(i) is not int or i in seen:
            raise ValueError("unexpected identifier")
        seen.add(i)
        counts["source_rows"]+=1
        if type(q) is not str or len(q)>1200 or not isinstance(eq,list) or not isinstance(av,list) or len(eq)!=1 or len(av)!=1:
            counts["input_or_label_shape"]+=1
            continue
        try:
            name,expr=eq[0].split("=",1)
            if name.strip().lower()!="x":
                raise ValueError("not a single result")
            prog=parse(expr)
            n=sum(t=="binary" for t,_ in prog)
            expected=Q(av[0])
            if execute(prog,Q)!=expected:
                raise ValueError("discordant numeric annotation")
        except (ArithmeticError,Unsupported,ValueError,TypeError):
            counts["unverified_formula"]+=1
            continue
        if n<2:
            counts["single_step"]+=1
            continue
        tag=key(q)
        reason=other.reason(tag)
        if reason:
            counts["excluded_previous_"+reason]+=1
            continue
        reason=unique.reason(tag)
        if reason:
            counts["excluded_within_panel_"+reason]+=1
            continue
        unique.add(tag)
        phrase=POINT_ZERO.sub(r"\1",q)
        codes={"+":0,"-":1,"*":2,"/":3}
        operations=[v for k,v in prog if k=="binary"]
        reference=[codes[v] for v in operations] if all(v in codes for v in operations) else None
        rows.append(dict(question=phrase,answer=f"#### {expected}",steps=n,reference_operator_ids=reference))
        counts["accepted"]+=1
        counts[f"accepted_steps_{n}"]+=1
    # Seal order and normalized text and target without publishing any rows.
    sealed=[{k:v for k,v in r.items() if k!="reference_operator_ids"} for r in rows]
    seal=sha256(json.dumps(sealed,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if seal!=PANEL_PIN:
        raise ValueError("panel differs from the sealed, pre-evaluation manifest")
    return rows,counts,seal


def run(a):
    torch.set_num_threads(a.threads)
    rows,counts,seal=panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    out=dict(source_sha256=PIN,panel_sha256=seal,filters=counts,gram_jaccard_threshold=.8)
    if not a.weights:
        return out
    ranker=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic components")
        ranker.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    cache={}
    correct=[]
    scores=[]
    start=time.perf_counter()
    for weights in a.weights:
        m=evaluate(weights,rows,core,ranker,with_indices=True,arith_cache=cache,trace_audit=True)
        indices=set(m.pop("verified_indices")["neural"])
        correct.append(indices)
        m["paired_against_first"]=paired_changes(correct[0],indices)
        m["by_length"]={str(n):{"rows":sum(row["steps"]==n for row in rows),
                                 "correct":sum(rows[i]["steps"]==n for i in indices)}
                        for n in sorted({r["steps"] for r in rows})}
        scores.append(m)
    out.update(models=scores,wall_seconds=time.perf_counter()-start)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for keyname in ("aggregate","gsm","svamp","asdiv"):
        p.add_argument(keyname,type=Path)
    p.add_argument("weights",type=Path,nargs="*")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    print(json.dumps(run(p.parse_args()),indent=2))
