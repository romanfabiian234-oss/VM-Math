"""Pinned GSM8K TRAIN final-step auxiliary receipts; no raw archival or fitting."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from operator import add,mul,sub
import re

import vm_gsm8k_two_step_plan_data as source
from vm_gsm8k_one_step_supervision import _EXTRA_AMBIGUITY
from vm_authentic_pair_op_data_v41 import _physical, training_rows as prior_first

SOURCE_PATH=source.SOURCE_PATH
OPS={'+':add,'-':sub,'*':mul}
PREFIX=re.compile(r'\s*([0-9]+)\s*([+*\-/])\s*([0-9]+)\s*=\s*([0-9]+)\s*')
LIMITS=(31,127,511)


def _prefix_integer(marker):
    m=PREFIX.fullmatch(marker)
    if not m:
        return None
    a,op,b,out=m.groups()
    a,b,out=map(int,(a,b,out))
    if op=='/':
        if b==0 or a%b:
            return None
        actual=a//b
    else:
        actual=OPS[op](a,b)
    if actual!=out:
        return None
    return out


def verify_record(record,index=0):
    """Return (reason, row, final_scalar_verified); input is one original record."""
    if not isinstance(record,dict) or not isinstance(record.get('question'),str) or not isinstance(record.get('answer'),str):
        return 'malformed_source_record',None,False
    text=record['question']; trace=record['answer']
    marks=source.MARK.findall(trace)
    if len(marks)<2 or trace.count('<<')!=len(marks) or trace.count('>>')!=len(marks):
        return 'not_two_or_more_well_formed_markers',None,False
    m=source.CALC.fullmatch(marks[-1])
    if m is None:
        return 'last_marker_not_simple_unsigned_integer_plus_minus_times',None,False
    a,op,b,result=m.groups()
    a,b,result=map(int,(a,b,result))
    if OPS[op](a,b)!=result:
        return 'last_marker_arithmetic_mismatch',None,False
    m=source.FINAL.search(trace)
    if m is None or int(m[1])!=result:
        return 'last_marker_not_exact_final_gold',None,False
    # Once final total is established, remaining checks concern provenance.
    earlier=[_prefix_integer(s) for s in marks[:-1]]
    if any(v is None for v in earlier):
        return 'unverified_preceding_integer_calculation',None,True
    if a==b:
        return 'same_final_operands_no_unique_roles',None,True
    if source.AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text):
        return 'ambiguous_raw_number_notation',None,True
    physical=_physical(text)
    digits=[v for _,_,_,v in physical]
    if not 1<=len(digits)<=16 or len(source.TOKEN.findall(text.lower()))>192:
        return 'raw_token_capture_outside_capacity',None,True
    valid=[]
    for side,(intermediate,literal) in enumerate(((a,b),(b,a))):
        if earlier.count(intermediate)==1 and digits.count(intermediate)==0 and digits.count(literal)==1 and literal not in earlier:
            valid.append((side,intermediate,literal))
    if len(valid)!=1:
        if not any(earlier.count(v)==1 for v in (a,b)):
            return 'no_unique_preceding_result_operand',None,True
        if any(v in earlier and v in digits for v in (a,b)):
            return 'visible_operand_also_matches_preceding_result',None,True
        return 'other_operand_not_unique_literal_or_orientation',None,True
    side,intermediate,literal=valid[0]
    previous=earlier.index(intermediate)
    pointer=digits.index(literal)
    assert all(text[p:q].isascii() and text[p:q].isdigit() for _,p,q,_ in physical)
    assert result==(OPS[op](intermediate,digits[pointer]) if side==0 else OPS[op](digits[pointer],intermediate))
    return None,{
        'id':f'gsm8k-train-{index}','text':text,'operand_pointer':pointer,'operator':op,
        'accumulator_side':'left' if side==0 else 'right',
        'verified_intermediate':intermediate,'verified_final':result,'source_trace_depth':len(marks),
        'predecessor_annotation_index':previous,'predecessor_gap':len(marks)-1-previous,
        'numeric_token_indices':[i for i,_,_,_ in physical],
        'numeric_char_spans':[[p,q] for _,p,q,_ in physical],
        'provenance':{'source':'GSM8K','split':'train','commit':source.SOURCE_COMMIT,
                      'task_kind':'final_step_aux_only','source_row_index':index,
                      'max_final_inputs_and_result':max(a,b,result),
                      'semantics_independently_reviewed':False},
    },True


def _load(source_path):
    orig=source._read(source_path)
    reasons=Counter(); good=[]; seen=set(); final_scalar=0; depth=Counter()
    for i,row in enumerate(orig):
        why,parsed,exact=verify_record(row,i)
        final_scalar+=exact
        if exact:
            depth[len(source.MARK.findall(row['answer']))]+=1
        if why is not None:
            reasons[why]+=1
        elif parsed['text'] in seen:
            reasons['duplicate_exact_question']+=1
        else:
            good.append(parsed); seen.add(parsed['text'])
    assert sum(reasons.values())+len(good)==len(orig)
    return orig,good,reasons,final_scalar,depth


def training_rows(source_path=SOURCE_PATH,limit=127,*,exclude_existing_train_anchors=False):
    """Ephemeral final-action supervision from original TRAIN records only."""
    if type(limit) is not int or limit not in LIMITS:
        raise ValueError('limit must be 31, 127 or 511')
    _,rows,_,_,_=_load(source_path)
    bounded=[r for r in rows if r['provenance']['max_final_inputs_and_result']<=limit]
    if not exclude_existing_train_anchors:
        return bounded
    prior=prior_first(source=source_path,limit=127)+source.training_rows(source=source_path,limit=127)
    ids={r['id'] for r in prior}
    questions={r['text'] for r in prior}
    return [r for r in bounded if r['id'] not in ids and r['text'] not in questions]


def _summary(rows):
    by_depth=defaultdict(Counter)
    for r in rows:
        by_depth[r['source_trace_depth']][r['operator']]+=1
    references=[(r['id'],r['operand_pointer'],r['operator'],r['accumulator_side'],r['predecessor_annotation_index'])
                for r in rows]
    digest=lambda obj:sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    return {'rows':len(rows),'by_op':dict(Counter(r['operator'] for r in rows)),
            'by_annotation_depth_and_op':{d:dict(c) for d,c in sorted(by_depth.items())},
            'by_accumulator_side':dict(Counter(r['accumulator_side'] for r in rows)),
            'subtraction_by_accumulator_side':dict(Counter(r['accumulator_side'] for r in rows if r['operator']=='-')),
            'predecessor_gaps':dict(Counter(r['predecessor_gap'] for r in rows)),
            'texts_sha256':digest(sorted(r['text'] for r in rows)),'target_sha256':digest(references)}


def audit_source(source_path=SOURCE_PATH):
    original,rows,rejected,final_only,depth=_load(source_path)
    earlier=prior_first(source=source_path,limit=127)
    main=source.training_rows(source=source_path,limit=127)
    v41={r['id'] for r in earlier}; v46={r['id'] for r in main}
    v41_text={r['text'] for r in earlier}; v46_text={r['text'] for r in main}
    bounded=[r for r in rows if r['provenance']['max_final_inputs_and_result']<=127]
    disjoint=[r for r in bounded if r['id'] not in v41|v46 and r['text'] not in v41_text|v46_text]
    return {'source':source.SOURCE_URL,'source_commit':source.SOURCE_COMMIT,'source_sha256':source.SOURCE_SHA256,
            'license':source.LICENSE_URL,'source_rows':len(original),'split':'TRAIN only',
            'eligible_for_scalar_final_total_check':final_only,'verified_final_total_annotation_depth':dict(depth),
            'scalar_final_total_verified_without_usable_role_receipt':final_only-len(rows),
            'verified_role_rows_unbounded':len(rows),'exclusive_rejections':dict(rejected),
            'by_final_input_and_result_ceiling':{str(n):_summary([
                r for r in rows if r['provenance']['max_final_inputs_and_result']<=n]) for n in LIMITS},
            'ceiling_127_existing_train_overlap':{
                'V41_ids':sum(r['id'] in v41 for r in bounded),'V41_text':sum(r['text'] in v41_text for r in bounded),
                'V46_ids':sum(r['id'] in v46 for r in bounded),'V46_text':sum(r['text'] in v46_text for r in bounded),
                'outside_both':_summary(disjoint)},
            'limits':['Structural annotation/provenance, never independently assigned natural-language roles.',
                      'Unique prior annotation match and unique visible literal are required; equal numeric candidate roles are refused.',
                      'No final or prefix trace is supplied in text. This is final-step-only supervision, not an audited whole plan.',
                      'Ceiling applies to terminal operands/result; unrelated visible digits and earlier calculations may exceed it.',
                      'No TEST, held data, model scores, training or per-row raw publication.']}
