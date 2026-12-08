"""Aggregate only GSM-IC coverage under the final-action grounding contract."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from experiment_queue import atomic
from vm_authentic_final_step_v55 import SOURCE_PATH,training_rows,verify_record
from vm_gsm8k_two_step_plan_data import SOURCE_SHA256
from audit_gsm8k_official_test_planners import TEST_SHA256

IC_2=Path('/tmp/vm-gsm-ic-2step-0c1da1.json')
IC_M=Path('/tmp/vm-gsm-ic-mstep-0c1da1.json')
TEST=Path('/tmp/vm-gsm8k-official-test-3101c7d.jsonl')
PIN={'two':(IC_2,'0a8c2ae7991feeefb4bc723a4dbd573f1096fcd71670652793bc3a1b3e13408c'),
     'multi':(IC_M,'152897a5df9ff1aa845a79c47086c88c96d21ff89c4a414f46a783b4a24ca0cf')}
SOURCE_COMMIT='0c1da13552afcc5d995d6f1ad5288417cb110246'
BLIND_MIN=20


def read(path,sha):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=sha:raise ValueError("unexpected input byte seal")
    return data


def normalized(text):
    return " ".join(text.casefold().split())


def shape(text):
    return re.sub(r"[0-9]+","<num>",normalized(text))


def nums(prompt):
    return [int(x) for x in re.findall(r"[0-9]+",prompt)]


def variants_non_ambiguous(base,rows):
    n=nums(base["text"])
    if len(n)!=len(base["numeric_char_spans"]) or len(set(n))!=len(n):
        return Counter(disallowed_raw_duplicate_numbers=len(rows))
    c=Counter();presence=set();unique=set()
    for r in rows:
        if r["answer"]!=str(base["verified_final"]):
            c["different_variant_answer"]+=1;continue
        prompt=r["new_question"];m=nums(prompt)
        if len(m)!=len(n)+1 or len(set(m))!=len(m):
            c["not_exactly_one_new_unique_number"]+=1;continue
        inserted=set(m)-set(n)
        if len(inserted)!=1 or next(iter(inserted))==base["verified_intermediate"]:
            c["inserted_value_ambiguous_or_equals_known_prefix"]+=1;continue
        new=next(iter(inserted)); k=m.index(new)
        if [*m[:k],*m[k+1:]]!=n:
            c["other_physical_order_changed"]+=1;continue
        if normalized(prompt) in unique:
            c["exact_duplicate_variant"]+=1;continue
        unique.add(normalized(prompt))
        c["retained_variants"]+=1
        c["retained_topic:"+r["sentence_label"]]+=1
        presence.add(r["sentence_label"])
    if presence:c["has_any_variant_parents"]=1
    if presence=={'in_topic','out_topic'}:c["has_both_topic_variant_parents"]=1
    return c


def run(train,test,files):
    c=process_time()
    orig={normalized(r["question"]):(i,r) for i,r in enumerate(map(json.loads,read(train,SOURCE_SHA256).splitlines()))}
    testq={normalized(r["question"]) for r in map(json.loads,read(test,TEST_SHA256).splitlines())}
    fit=training_rows(exclude_existing_train_anchors=True,source_path=train)
    exact={normalized(r["text"]) for r in fit};masked={shape(r["text"]) for r in fit}
    if len(fit)!=429:raise ValueError("unexpected frozen fit")
    sections={};accepted=set()
    for name,(path,seal) in files.items():
        data=json.loads(read(path,seal));parents={}
        for r in data:parents.setdefault(normalized(r["original_question"]),[]).append(r)
        totals=Counter(source_variants=len(data),source_parents=len(parents))
        for k,rows in parents.items():
            totals.update(dict(upstream_gsm_train_exact=k in orig,upstream_gsm_test_exact=k in testq,
                         actual_fit_exact=k in exact,actual_fit_digit_masked=shape(k) in masked))
            if k not in orig:
                totals["no_pinned_gsm_train_trace"]+=1;continue
            i,p=orig[k];problem,verified,_=verify_record(p,i)
            if verified is None:
                totals["ineligible:"+problem]+=1;continue
            if verified["provenance"]["max_final_inputs_and_result"]>127:
                totals["ineligible:above_terminal_ceiling"]+=1;continue
            if any(r["answer"]!=str(verified["verified_final"]) for r in rows):
                totals["ineligible:contradictory_released_answer"]+=1;continue
            totals["verified_structural_parent"]+=1
            if shape(k) in masked:
                totals["verified_but_actual_fit_overlap"]+=1;continue
            totals["verified_actual_fit_disjoint_parent"]+=1
            keep=variants_non_ambiguous(verified,rows)
            totals.update(keep)
            if keep["has_both_topic_variant_parents"]:accepted.add(k)
        sections[name]=dict(totals)
    return dict(results=sections,origin_commit=SOURCE_COMMIT,sha256s={k:v[1] for k,v in files.items()},
      fit_inventory=429,cpu_seconds=process_time()-c,distinct_verified_actual_fit_disjoint_parents_with_both_topics=len(accepted),
      gate=len(accepted)>=BLIND_MIN,minimum_parent_clusters=BLIND_MIN,
      notes=["GSM-IC authors' development source can overlap upstream GSM8K TRAIN.",
      "Scope removes exact or digit-masked overlap against the actual fitted 429, not all possible semantic near-duplicates.",
      "A large variant count is not a large independent family count. No source rows, prompts or fitted scores included."])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=SOURCE_PATH);p.add_argument("--test",type=Path,default=TEST)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    result=run(a.train,a.test,PIN)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))
