"""Author-calculator operation DAGs, pinned official GSM8K TRAIN only.

Unique numeric provenance is checked; this does not certify that the
author's calculations capture every natural-language semantic condition.
No examples or annotated rationale are written by the census.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from vm_gsm8k_two_step_plan_data import (
    AMBIGUOUS, MARK, FINAL, TOKEN, SOURCE_PATH, SOURCE_SHA256, SOURCE_COMMIT,
    SOURCE_URL, LICENSE_URL, _read, training_rows as original_twostep,
)

CALC = re.compile(r'\s*([0-9]{1,6})\s*([+*/-])\s*([0-9]{1,6})\s*=\s*([0-9]{1,6})\s*')
NUM = re.compile(r'[0-9]{1,6}')
CAPS = (31, 127, 511)
MAX_NUMBERS = 8
MAX_TOKENS = 192


def apply(a, op, b):
    if op == '+':
        return a+b
    if op == '-':
        return a-b
    if op == '*':
        return a*b
    if op == '/' and a > 0 and b > 0 and a % b == 0:
        return a//b
    return None


def screen(raw,index):
    text, annot = raw['question'], raw['answer']
    spans = MARK.findall(annot)
    if not 2 <= len(spans) <= 4 or len(spans) != annot.count('<<') or len(spans) != annot.count('>>'):
        return 'not_two_to_four_complete_annotations', None
    parsed = [CALC.fullmatch(x) for x in spans]
    if not all(parsed):
        return 'unsupported_binary_annotation', None
    tuples = [(int(m[1]),m[2],int(m[3]),int(m[4])) for m in parsed]
    if any(apply(a,op,b)!=c for a,op,b,c in tuples):
        return 'inexact_division_or_arithmetic_mismatch', None
    final = FINAL.search(annot)
    if not final or len(final[1]) > 6 or int(final[1]) != tuples[-1][-1]:
        return 'annotation_final_integer_mismatch', None
    if AMBIGUOUS.search(text) or any(c.isnumeric() and not c.isascii() for c in text):
        return 'unsupported_raw_numeric_notation', None
    tokens = list(TOKEN.finditer(text))
    if len(tokens) > MAX_TOKENS:
        return 'too_many_raw_tokens', None
    physical = [(i,m.span(),int(m[0])) for i,m in enumerate(tokens) if NUM.fullmatch(m[0])]
    if not 2 <= len(physical) <= MAX_NUMBERS or any(m[0].isdigit() and not NUM.fullmatch(m[0]) for m in tokens):
        return 'unsupported_raw_number_inventory', None
    refs = defaultdict(list)
    for i, (_,_,value) in enumerate(physical):
        refs[value].append(('raw',i))
    path, trace = [], []
    for i,(a,op,b,c) in enumerate(tuples):
        ar,br = refs[a],refs[b]
        if not ar or not br:
            return 'operand_not_visible_or_prior_result', None
        if len(ar)!=1 or len(br)!=1:
            return 'ambiguous_numeric_provenance', None
        path.append(dict(op=op,left=ar[0],right=br[0]))
        trace.append(c)
        refs[c].append(('step',i))

    used_steps, used_raw = set(), set()
    pending = [len(path)-1]
    while pending:
        i=pending.pop()
        if i in used_steps:
            continue
        used_steps.add(i)
        for k,j in (path[i]['left'],path[i]['right']):
            if k=='step':
                pending.append(j)
            else:
                used_raw.add(j)
    if len(used_steps)!=len(path):
        return 'dead_or_disconnected_annotated_steps', None

    width = max([v for _,_,v in physical]+trace)
    row=dict(id=f'gsm8k-train-{index}',prompt=text,path=path,trace=trace,answer=trace[-1],
             numeric_token_indices=[i for i,_,_ in physical],
             numeric_char_spans=[span for _,span,_ in physical],
             provenance=dict(split='train',commit=SOURCE_COMMIT,source_row_index=index,
                             max_visible_or_trace=width,used_raw=sorted(used_raw),physical_width=len(physical),
                             author_trace_replayed=True,semantics_independently_reviewed=False))
    return None,row


def _candidates(source):
    raw = _read(source)
    bad = Counter()
    good, seen = [], set()
    for i,x in enumerate(raw):
        why,row = screen(x,i)
        if why is not None:
            bad[why]+=1
        elif row['prompt'] in seen:
            bad['duplicate_exact_question']+=1
        else:
            seen.add(row['prompt'])
            good.append(row)
    assert len(good)+sum(bad.values())==len(raw)
    return len(raw),good,bad


def training_rows(source=SOURCE_PATH,limit=127,include_division=True):
    if type(limit) is not int or limit not in CAPS or type(include_division) is not bool:
        raise ValueError('invalid audited cohort limits')
    _,rows,_ = _candidates(source)
    return [r for r in rows if r['provenance']['max_visible_or_trace']<=limit and
            (include_division or all(n['op']!='/' for n in r['path']))]


def _summarize(rows, original_ids):
    ids={r['id'] for r in rows}
    fingerprint=[[r['id'],r['path'],r['trace']] for r in rows]
    branch=0
    sharing=0
    for r in rows:
        uses=Counter(ref for n in r['path'] for ref in (n['left'],n['right']) if ref[0]=='step')
        branch+=any(n['left'][0]==n['right'][0]=='step' and n['left']!=n['right'] for n in r['path'])
        sharing+=any(count>1 for count in uses.values())
    return dict(rows=len(rows),depth=Counter(len(r['path']) for r in rows),
                physical_numerals=Counter(r['provenance']['physical_width'] for r in rows),
                operations=Counter(n['op'] for r in rows for n in r['path']),
                ordered_sequences=Counter(''.join(n['op'] for n in r['path']) for r in rows),
                merges_distinct_intermediate_results=branch,reuses_intermediate=sharing,
                original_strict_two_step_total=len(original_ids),original_overlap=len(ids&original_ids),
                independent_label_sha256=sha256(json.dumps(fingerprint,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def census(source=SOURCE_PATH):
    total,rows,bad=_candidates(source)
    counts={}
    for cap in CAPS:
        cohort=[r for r in rows if r['provenance']['max_visible_or_trace']<=cap]
        old={r['id'] for r in original_twostep(source,cap)}
        counts[cap]=dict(all_ops=_summarize(cohort,old),
                         excluding_division=_summarize([r for r in cohort if all(n['op']!='/' for n in r['path'])],old))
    return dict(source=SOURCE_URL,commit=SOURCE_COMMIT,source_sha256=SOURCE_SHA256,split='train',
                license='MIT',license_url=LICENSE_URL,total=total,rejected=bad,
                otherwise_eligible_before_width_cap=len(rows),by_ceiling=counts)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=SOURCE_PATH)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(census(args.source),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
