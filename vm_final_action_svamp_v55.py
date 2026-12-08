"""Pinned SVAMP oracle-prefix diagnostic rows, ephemeral and EVAL ONLY."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from operator import add,mul,sub
from pathlib import Path
import re
from time import process_time

from audit_svamp_two_step_scope_v50 import GSM_TRAIN, SOURCE_PATH, SOURCE_SHA256, TOKEN, TRAIN_SHA
from audit_svamp_two_step_scope_v50 import cohort as _svamp_scope

V50_TEXT_SHA256="4c78114620708fcb4e3bccf7d73c18969c3f66b2398f0cb4a12090317ee4bf4f"
V50_TARGET_SHA256="41c17836e37340d9098823950d0d331a93161f8717f4b186d1c99134e9d7eb51"
OPS={"+":("add",add),"-":("sub",sub),"*":("mul",mul)}
_SMALL=("zero","one","two","three","four","five","six","seven","eight","nine",
        "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen",
        "eighteen","nineteen")
_TENS=("","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety")


def _digest(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _under_hundred(n):
    if n<20:
        return _SMALL[n]
    q,r=divmod(n,10)
    return _TENS[q]+(" "+_SMALL[r] if r else "")


def _written(prompt,n):
    """Conservatively exclude standard spelled representations of the prefix."""
    tokens=" ".join(re.findall(r"[a-z]+",prompt.lower()))
    if n<100:
        forms={_under_hundred(n)}
        if n==0: forms.add("nought")
        if n==12: forms.add("dozen")
        if n==24: forms.add("two dozen")
        if n==6: forms.add("half dozen")
    else:
        # V50 independently restricts all numeric intermediates to 0..127.
        suffix=n-100
        forms={"one hundred","a hundred"} if not suffix else {
            a+b+_under_hundred(suffix) for a in ("one hundred","a hundred")
            for b in (" "," and ")}
    return any(re.search(r"(?:^| )"+re.escape(form)+r"(?: |$)",tokens) for form in forms)


def _convert(row):
    text=row["text"]
    words=[m.group() for m in TOKEN.finditer(text.lower())]
    number_tokens=[i for i,w in enumerate(words) if re.fullmatch("[0-9]+",w)]
    spans=row["numeric_char_spans"]
    if (not isinstance(row["id"],str) or not row["id"] or row["depth"]!=2
            or number_tokens!=row["numeric_token_indices"] or len(spans)!=len(number_tokens)):
        raise ValueError("inconsistent pinned V50 numeral inventory")
    visible=[int(words[i]) for i in number_tokens]
    if any(not re.fullmatch("[0-9]+",text[lo:hi]) or int(text[lo:hi])!=n
           for n,(lo,hi) in zip(visible,spans)):
        raise ValueError("V50 decimal span does not match raw text")
    i,start,j,finish,k=row["plan"]
    if (not all(type(x) is int and 0<=x<len(visible) for x in (i,j,k))
            or len({i,j,k})!=3 or start not in OPS or finish not in OPS):
        raise ValueError("invalid pinned exact chain")
    prefix=OPS[start][1](visible[i],visible[j])
    answer=OPS[finish][1](prefix,visible[k])
    if (type(row["intermediate"]) is not int or type(row["answer"]) is not int
            or prefix!=row["intermediate"] or answer!=row["answer"]
            or not 0<=prefix<=127 or not 0<=answer<=127):
        raise ValueError("V50 offline exact replay mismatch")
    if prefix in visible:
        return "prefix_equals_visible_decimal",None
    if _written(text,prefix):
        return "prefix_spelled_in_prompt",None
    return None,{"id":row["id"],"prompt":text,"prefix_value":prefix,"final_number_index":k,
                "operation":OPS[finish][0],"prefix_is_left":True,"expected":answer,"depth":2}


def cohort(source=SOURCE_PATH,train=GSM_TRAIN):
    """Return ephemeral model rows plus content-free pinned aggregate receipts."""
    begin=process_time()
    rows,base=_svamp_scope(source,train)
    if (len(rows)!=94 or base["source_sha256"]!=SOURCE_SHA256
            or base["gsm8k_train_sha256"]!=TRAIN_SHA
            or base["accepted_text_sha256"]!=V50_TEXT_SHA256
            or base["target_sha256"]!=V50_TARGET_SHA256):
        raise ValueError("V50 strict published cohort seal differs")
    chosen=[];rejections=Counter()
    for row in rows:
        reason,item=_convert(row)
        if reason is None:
            chosen.append(item)
        else:
            rejections[reason]+=1
    if len(chosen)+sum(rejections.values())!=len(rows):
        raise RuntimeError("holdout accounting mismatch")
    receipt=dict(source_sha256=SOURCE_SHA256,gsm8k_train_sha256=TRAIN_SHA,
                 source_scope="official SVAMP challenge, external EVAL only",
                 baseline_v50_rows=len(rows),rows=len(chosen),
                 v50_text_sha256=V50_TEXT_SHA256,v50_target_sha256=V50_TARGET_SHA256,
                 rejected=dict(sorted(rejections.items())),
                 normalized_overlap_exclusions=dict(base["normalized_overlaps_removed"]),
                 ordered_id_sha256=_digest([x["id"] for x in chosen]),
                 ordered_prompt_sha256=_digest([(x["id"],x["prompt"]) for x in chosen]),
                 target_sha256=_digest([{k:v for k,v in x.items() if k!="prompt"} for x in chosen]),
                 operations=dict(sorted(Counter(x["operation"] for x in chosen).items())),
                 orientation="canonical V50 left-fold (commutative nesting already normalized)",
                 oracle_prefix_supplied_externally=True,
                 permitted_use="diagnosis only; never training, hyperparameters, thresholds, model selection",
                 no_raw_or_per_example_export=True,
                 cpu_seconds=process_time()-begin)
    return chosen,receipt


def holdout_rows(source=SOURCE_PATH,train=GSM_TRAIN):
    return cohort(source,train)[0]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE_PATH)
    p.add_argument("--train",type=Path,default=GSM_TRAIN)
    args=p.parse_args()
    _,report=cohort(args.source,args.train)
    print(json.dumps(report,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
