"""Pure two-fact permutations under disjoint, independently checked numeric clauses."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from itertools import chain
from time import perf_counter,process_time

import numpy as np
import torch
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from learned_gsm_baseline import read,tokens
from learned_trace_planner import WORDS
from neural_trace_corpus import Unresolved,annotation,mentions


SPLIT=re.compile(r"(?<=[.?!])\s+")
NO=re.compile(r"\b(then|after|before|first|second|last|next|later|already|another|also|instead|respectively|previously|they|their|them|those|this|these|he|she|his|hers?|him|its|it|same|therefore|however|but|remaining)\b",re.I)
END=re.compile(r"\b(how many|what is|how much)\b",re.I)
ANCHOR=re.compile(r"^([A-Z][a-z]*|The [a-z]+)\s+")
LATER=re.compile(r"\b(former|latter|last mentioned|respectively|last one|previous|earlier)\b",re.I)
PRONOUNS={"He","She","They","His","Her","Their","It","Its","This","That","Those","These"}


def pair_position(parts,extended):
    if not extended:
        if len(parts)!=3 or not all(z.endswith(".") for z in parts[:2]) or not parts[2].endswith("?"):
            raise ValueError("not_two_fact_sentences")
        if any(NO.search(x) or len(tokens(x))<5 or not x[0].isalpha() for x in parts[:2]) or not END.search(parts[2]):
            raise ValueError("potential_temporal_or_referential_dependency")
        v=[tuple(n for _,n in mentions(x,words=True)) for x in parts]
        if not v[0] or not v[1] or v[2]:
            raise ValueError("numeric_facts_not_isolated")
        return 0,v
    if not 3<=len(parts)<=7 or not (
          all(z.endswith(".") for z in parts[:-1]) and parts[-1].endswith("?") and END.search(parts[-1])):
        raise ValueError("not_in_sentence_scope")
    values=[tuple(v for _,v in mentions(x,words=True)) for x in parts]
    if values[-1]: raise ValueError("numeric_facts_not_isolated")
    for left in range(len(parts)-2):
        touched=parts[left:left+2]
        if any(NO.search(x) or len(tokens(x))<5 or not x[0].isalpha() for x in touched):
            continue
        if any(LATER.search(x) for x in parts):
            continue
        if not values[left] or not values[left+1]: continue
        if extended and left+2<len(parts)-1:
            follow=parts[left+2]
            first=ANCHOR.match(follow)
            if not first or first[1] in PRONOUNS or NO.search(follow):
                continue
        if extended and left+2==len(parts)-1 and re.search(r"\b(he|she|his|her|their|they|them|it|its|those|these|this|same)\b",parts[-1],re.I):
            continue
        return left,values
    raise ValueError("potential_dependency_or_non_numeric_fact")


def audited_swap(row,extended=False):
    q=row["question"].strip()
    s=SPLIT.split(q)
    i,values=pair_position(s,extended)
    nums=tuple(chain.from_iterable(values))
    if len(set(nums))!=len(nums) or any(not (0<v<10**8 and v.denominator==1) for v in nums):
        raise ValueError("ambiguous_or_out_of_scope_quantities")
    parts=s.copy()
    parts[i],parts[i+1]=parts[i+1],parts[i]
    text=" ".join(parts)
    if len(tokens(text))>=WORDS:
        raise ValueError("outside_model_text_budget")
    try:
        _,u=annotation(q,row["answer"],word_numbers=True)
        _,v=annotation(text,row["answer"],word_numbers=True)
    except Unresolved:
        raise ValueError("exact_trace_not_corroborated") from None
    if len(u)!=len(v) or not 1<=len(u)<=8:
        raise ValueError("outside_program_budget")
    alternate=values.copy()
    alternate[i],alternate[i+1]=alternate[i+1],alternate[i]
    swapped=tuple(chain.from_iterable(alternate))
    translate={j:nums.index(z) for j,z in enumerate(swapped)}
    def shape(t,remap):
        link=lambda k:remap.get(k,k)
        return [(m.op,tuple(sorted(map(link,m.left_slots))),tuple(sorted(map(link,m.right_slots))),m.result)
                for m in t]
    if shape(u,{})!=shape(v,translate):
        raise ValueError("permutation_changed_operand_grounding")
    head=sum(len(x) for x in values[:i])
    mid=head+len(values[i])
    tail=mid+len(values[i+1])
    used={j for a in u for j in (*a.left_slots,*a.right_slots)}
    if not used.intersection(range(head,mid)) or not used.intersection(range(mid,tail)):
        raise ValueError("one_sentence_not_used_in_grounded_trace")
    return text,len(u)


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    rows=read(a.gsm,"test")
    distribution=Counter();items=[];selected=[]
    for i,row in enumerate(rows):
        try:
            alt,n=audited_swap(row,a.extended)
        except ValueError as exc:
            distribution[exc.args[0]]+=1
            continue
        distribution["eligible"]+=1
        items.extend((row,dict(question=alt,answer=row["answer"])))
        selected.append(dict(id=i,original=row["question"],permuted=alt,operations=n))
    raw=json.dumps(selected,sort_keys=True,separators=(",",":")).encode()
    if a.private_out:
        t=a.private_out.with_suffix(".tmp");t.write_bytes(raw);t.replace(a.private_out)
    if len(selected)<15:
        return dict(rows=len(rows),eligible=len(selected),exclusions=distribution,sha256=sha256(raw).hexdigest(),
                    outcomes=None,reason="insufficient screened paired comparisons before inference")
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("bad arithmetic checkpoints")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    cache={}
    result={}
    for path in a.weights:
        obj=load_checkpoint(path)
        ev=evaluate(path,items,core,div,offline=False,loaded=obj,with_indices=True,arith_cache=cache)
        yes=set(ev["verified_indices"]["neural"])
        good1={r["id"] for j,r in enumerate(selected) if 2*j in yes}
        good2={r["id"] for j,r in enumerate(selected) if 2*j+1 in yes}
        result[path.name]=dict(original_correct=len(good1),reordered_correct=len(good2),both=len(good1&good2),
               original_only=sorted(good1-good2),reordered_only=sorted(good2-good1),counts=ev["counters"]["neural"])
    return dict(rows=len(rows),eligible=len(selected),exclusions=distribution,sha256=sha256(raw).hexdigest(),
                outcomes=result,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                scope="literal swap and exact arithmetic reference verified; not full independent semantic equivalence")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--private-out",type=Path)
    p.add_argument("--extended",action="store_true")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
