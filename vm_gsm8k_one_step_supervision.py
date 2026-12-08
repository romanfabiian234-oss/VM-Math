"""Pinned GSM8K TRAIN one-step plans and separately labeled multi-step prefixes.

Only exact trace/number provenance, not independently verified language roles.
No external/held dataset and no public raw rows.
"""
from collections import Counter
from hashlib import sha256
import json
import re

import vm_gsm8k_two_step_plan_data as prior

SOURCE_PATH=prior.SOURCE_PATH
SOURCE_SHA256=prior.SOURCE_SHA256
LIMITS=(31,127,511)
_EXTRA_AMBIGUITY=re.compile(r'[0-9]\s+(?:,|\u2009|\u202f)\s*[0-9]|[0-9]\s*[%‰]|(?<=\d)[\u2009\u202f](?=\d)')


def _screen(raw,i):
    text,trace=raw['question'],raw['answer']
    marks=prior.MARK.findall(trace)
    if len(marks)!=1 or trace.count('<<')!=1 or trace.count('>>')!=1:
        return 'not_exactly_one_calculator_span',None
    m=prior.CALC.fullmatch(marks[0])
    if m is None:
        return 'not_binary_unsigned_integer_plus_minus_times',None
    x,op,y,z=m.groups()
    a,b,result=map(int,(x,y,z))
    if a==b:
        return 'operand_values_not_distinct',None
    if prior._apply(a,op,b)!=result:
        return 'arithmetic_invalid',None
    final=prior.FINAL.search(trace)
    if final is None or int(final[1])!=result:
        return 'final_answer_not_equal_trace_integer',None
    if prior.AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text):
        return 'ambiguous_digit_notation',None
    spans=[(j,m.start(),m.end(),int(m.group()))
           for j,m in enumerate(prior.TOKEN.finditer(text.lower()))
           if m.group().isdigit()]
    digits=[n for _,_,_,n in spans]
    if not 2<=len(digits)<=6:
        return 'not_two_to_six_physical_digits',None
    if digits.count(a)!=1 or digits.count(b)!=1:
        return 'operand_not_unique_physical_mention',None
    i0,i1=digits.index(a),digits.index(b)
    plan=[i0,op,i1]
    assert prior._apply(digits[i0],op,digits[i1])==result
    assert all(text[start:end].isascii() and text[start:end].isdigit() for _,start,end,_ in spans)
    return None,{'id':f'gsm8k-train-{i}','text':text,'plan':plan,
                 'answer':result,'status':'unique',
                 'numeric_token_indices':[j for j,_,_,_ in spans],
                 'numeric_char_spans':[[start,end] for _,start,end,_ in spans],
                 'distractor_pointer_indices':[j for j in range(len(digits)) if j not in (i0,i1)],
                 'provenance':{'source':'GSM8K','split':'train','commit':prior.SOURCE_COMMIT,
                               'source_row_index':i,'task_kind':'one_marked_step',
                               'max_visible_or_result':max([result,*digits]),
                               'author_trace_replayed':True,'semantics_independently_reviewed':False}}


def _candidates(source):
    data=prior._read(source)
    rejected=Counter(); rows=[]; seen=set()
    for i,x in enumerate(data):
        reason,r=_screen(x,i)
        if reason is not None:
            rejected[reason]+=1
        elif r['text'] in seen:
            rejected['duplicate_exact_question']+=1
        else:
            seen.add(r['text'])
            rows.append(r)
    assert len(rows)+sum(rejected.values())==len(data)
    return len(data),rows,rejected


def training_rows(source=SOURCE_PATH,limit=127,*,allow_distractors=True):
    """Return one-marked-step rows whose *all* visible quantities and result fit."""
    if type(limit) is not int or limit not in LIMITS:
        raise ValueError('choose 31, 127 or 511')
    _,rows,_=_candidates(source)
    return [r for r in rows if r['provenance']['max_visible_or_result']<=limit
            and (allow_distractors or not r['distractor_pointer_indices'])]


def first_step_observations(source=SOURCE_PATH,limit=127):
    """Optional separate genuine two-step prefixes; THESE ARE NOT one-step tasks."""
    out=[]
    for r in prior.training_rows(source=source,limit=limit):
        numbers=[int(r['text'][i:j]) for i,j in r['numeric_char_spans']]
        i,op,j,_,k=r['plan']
        desc=dict(r)
        desc.pop('answer')
        desc.update(plan=[i,op,j],observed_step_result=prior._apply(numbers[i],op,numbers[j]),
                    provenance=dict(r['provenance'],task_kind='multistep_first_observation'),
                    later_operand_pointer=k)
        desc.pop('status')
        out.append(desc)
    return out


def _summary(rows):
    fingerprint=sha256(json.dumps(sorted(r['text'] for r in rows),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    return {'count':len(rows),'by_op':dict(Counter(r['plan'][1] for r in rows)),'texts_sha256':fingerprint}


def audit_source(source=SOURCE_PATH):
    total,rows,rejected=_candidates(source)
    bounds={}
    for cap in LIMITS:
        subset=[r for r in rows if r['provenance']['max_visible_or_result']<=cap]
        branches={
            'all_strict_visible':subset,
            'exactly_two_digits':[r for r in subset if not r['distractor_pointer_indices']],
            'with_extra_digit_mentions':[r for r in subset if r['distractor_pointer_indices']],
            'separate_multistep_first_observations':first_step_observations(source=source,limit=cap),
        }
        bounds[str(cap)]={k:_summary(v) for k,v in branches.items()}
    return {'source':prior.SOURCE_URL,'source_sha256':SOURCE_SHA256,'split':'train',
            'license':'MIT','license_url':prior.LICENSE_URL,'source_rows':total,
            'unbounded_eligible':len(rows),'exclusive_rejections':dict(rejected),
            'by_ceiling':bounds,
            'caveat':'An extra digit is unused by the sole verified annotation, not proven irrelevant to human semantics. '
                     'The separate multi-step prefixes must not be treated as final one-step tasks.'}


def _aux_first_candidates(source):
    """Check the first two original annotations without using a final label."""
    data=prior._read(source)
    main=prior.training_rows(source=source,limit=127)
    blocked_ids={r['id'] for r in main}
    blocked_text={r['text'] for r in main}
    rows=[]; rejected=Counter(); seen=set()
    for i,raw in enumerate(data):
        rid=f'gsm8k-train-{i}'; text=raw['question']
        if rid in blocked_ids or text in blocked_text:
            rejected['main_109_id_or_exact_text_overlap']+=1
            continue
        trace=raw['answer']
        marks=prior.MARK.findall(trace)
        if len(marks)<2 or trace.count('<<')!=len(marks) or trace.count('>>')!=len(marks):
            rejected['fewer_than_two_valid_marker_delimiters']+=1
            continue
        a0,a1=(prior.CALC.fullmatch(x) for x in marks[:2])
        if not a0 or not a1:
            rejected['first_or_next_not_simple_unsigned_integer_plus_minus_times']+=1
            continue
        a,s,b,c=a0.groups(); d,t,e,f=a1.groups()
        a,b,c,d,e,f=map(int,(a,b,c,d,e,f))
        if prior._apply(a,s,b)!=c or prior._apply(d,t,e)!=f:
            rejected['annotation_arithmetic_mismatch']+=1
            continue
        if (d==c)==(e==c):
            rejected['next_step_not_unique_dependency']+=1
            continue
        if a==b:
            rejected['first_operand_values_not_distinct']+=1
            continue
        if prior.AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text):
            rejected['ambiguous_digit_notation']+=1
            continue
        toks=list(prior.TOKEN.finditer(text.lower()))
        spans=[(j,m.start(),m.end(),int(m.group())) for j,m in enumerate(toks) if m.group().isdigit()]
        values=[v for _,_,_,v in spans]
        if not 2<=len(spans)<=16 or len(toks)>192:
            rejected['raw_shape_capacity']+=1
            continue
        if values.count(a)!=1 or values.count(b)!=1:
            rejected['first_operand_not_unique_visible_digit_token']+=1
            continue
        if text in seen:
            rejected['duplicate_exact_question']+=1
            continue
        seen.add(text)
        ia,ib=values.index(a),values.index(b)
        assert all(text[start:end].isascii() and text[start:end].isdigit() for _,start,end,_ in spans)
        assert prior._apply(values[ia],s,values[ib])==c
        rows.append({'id':rid,'text':text,'plan':[ia,s,ib],'observed_step_result':c,
                     'numeric_token_indices':[j for j,_,_,_ in spans],
                     'numeric_char_spans':[[left,right] for _,left,right,_ in spans],
                     'provenance':{'source':'GSM8K','split':'train','commit':prior.SOURCE_COMMIT,
                                   'source_row_index':i,'task_kind':'multistep_first_calculation_aux_only',
                                   'max_first_operands_and_result':max(a,b,c),'max_visible_digit':max(values),
                                   'next_annotation_replayed':True,'final_answer_used':False,
                                   'semantics_independently_reviewed':False}})
    assert len(rows)+sum(rejected.values())==len(data)
    return rows,rejected,len(data)


def first_calculation_observations(source=SOURCE_PATH,limit=127):
    """Auxiliary multi-step prefixes not in V19 main 109. No final answer label."""
    if type(limit) is not int or limit not in LIMITS:
        raise ValueError('choose 31, 127 or 511')
    rows,_,_=_aux_first_candidates(source)
    return [r for r in rows if r['provenance']['max_first_operands_and_result']<=limit]


def audit_first_calculation_observations(source=SOURCE_PATH):
    rows,removed,total=_aux_first_candidates(source)
    bounds={}
    for cap in LIMITS:
        subset=[r for r in rows if r['provenance']['max_first_operands_and_result']<=cap]
        bounded=[r for r in subset if r['provenance']['max_visible_digit']<=cap]
        bounds[str(cap)]={
            'first_operands_and_result_bounded':_summary(subset),
            'all_visible_values_also_bounded':_summary(bounded),
        }
    return {'source':prior.SOURCE_URL,'source_sha256':SOURCE_SHA256,'split':'train','source_rows':total,
            'task_kind':'multistep_first_calculation_aux_only','main_109_excluded_by_id_and_text':True,
            'next_annotation_replayed':True,'final_answer_used_as_aux_label':False,
            'unbounded_eligible':len(rows),'exclusive_rejections':dict(removed),'by_ceiling':bounds}
