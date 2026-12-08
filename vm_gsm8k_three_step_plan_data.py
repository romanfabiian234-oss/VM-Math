"""Pinned GSM8K TRAIN exact three-step chain feasibility, not semantic roles."""
from collections import Counter
from hashlib import sha256
import json

import vm_gsm8k_two_step_plan_data as prior
from vm_gsm8k_one_step_supervision import _EXTRA_AMBIGUITY

SOURCE_PATH=prior.SOURCE_PATH
LIMITS=(31,127,511)


def _step(marker):
    m=prior.CALC.fullmatch(marker)
    if not m:
        return None
    a,op,b,c=m.groups()
    a,b,c=map(int,(a,b,c))
    if prior._apply(a,op,b)!=c:
        return None
    return a,op,b,c


def _link(previous,a,op,b):
    if a==previous and b!=previous:
        return b
    if b==previous and a!=previous and op in ('+','*'):
        return a
    return None


def _screen(raw,index,prefix_only=False):
    text,trace=raw['question'],raw['answer']
    marks=prior.MARK.findall(trace)
    if (len(marks)<4 if prefix_only else len(marks)!=3) or trace.count('<<')!=len(marks) or trace.count('>>')!=len(marks):
        return 'wrong_calculator_span_count',None
    parsed=[_step(s) for s in marks[:4 if prefix_only else 3]]
    if not all(parsed):
        return 'not_exact_simple_unsigned_integer_plus_minus_times',None
    a,o,b,c=parsed[0]; d,p,e,f=parsed[1]; g,q,h,z=parsed[2]
    k=_link(c,d,p,e); l=_link(f,g,q,h)
    if k is None or l is None:
        return 'not_a_unique_sequential_dependency',None
    if prefix_only:
        x,s,y,_=parsed[3]
        if (x==z)==(y==z):
            return 'next_step_does_not_consume_prefix_result_once',None
    else:
        ans=prior.FINAL.search(trace)
        if ans is None or int(ans.group(1))!=z:
            return 'final_marker_not_equal_exact_trace_result',None
    if len({a,b,k,l})!=4:
        return 'source_values_not_four_distinct_literals',None
    if c==f:
        return 'intermediate_values_are_indistinguishable',None
    if prior.AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text):
        return 'ambiguous_digit_notation',None
    tokens=list(prior.TOKEN.finditer(text.lower()))
    spans=[(i,m.start(),m.end(),int(m.group())) for i,m in enumerate(tokens) if m.group().isdigit()]
    nums=[v for _,_,_,v in spans]
    if not 4<=len(nums)<=8 or len(tokens)>192:
        return 'raw_shape_outside_4_to_8_digits_192_tokens',None
    if any(nums.count(x)!=1 for x in (a,b,k,l)):
        return 'source_literals_not_unique_physical_tokens',None
    if c in nums or f in nums:
        return 'intermediate_coincides_with_visible_literal',None
    i,j,m,n=(nums.index(x) for x in (a,b,k,l))
    plan=[i,o,j,p,m,q,n]
    mid1=prior._apply(nums[i],o,nums[j])
    mid2=prior._apply(mid1,p,nums[m])
    assert (mid1,mid2,prior._apply(mid2,q,nums[n]))==(c,f,z)
    assert all(text[left:right].isascii() and text[left:right].isdigit() for _,left,right,_ in spans)
    row={'id':f'gsm8k-train-{index}','text':text,'plan':plan,
         'numeric_token_indices':[i for i,_,_,_ in spans],
         'numeric_char_spans':[[left,right] for _,left,right,_ in spans],
         'distractor_pointer_indices':[i for i in range(len(nums)) if i not in (plan[0],plan[2],plan[4],plan[6])],
         'provenance':{'source':'GSM8K','split':'train','commit':prior.SOURCE_COMMIT,'source_row_index':index,
                       'task_kind':'longer_chain_prefix_three_only' if prefix_only else 'complete_three_step_chain',
                       'max_chain_value':max(a,b,k,l,c,f,z),'max_visible_value':max(nums),
                       'semantics_independently_reviewed':False}}
    if prefix_only:
        row['observed_step_three_result']=z
    else:
        row.update(answer=z,status='unique')
    return None,row


def _candidates(source,prefix_only=False):
    data=prior._read(source)
    accepted=[]; rejected=Counter(); seen=set()
    for i,r in enumerate(data):
        reason,row=_screen(r,i,prefix_only)
        if reason is not None:
            rejected[reason]+=1
        elif row['text'] in seen:
            rejected['duplicate_exact_question']+=1
        else:
            seen.add(row['text']); accepted.append(row)
    assert len(accepted)+sum(rejected.values())==len(data)
    return len(data),accepted,rejected


def _pick(rows,limit,allow_distractors):
    if type(limit) is not int or limit not in LIMITS:
        raise ValueError('choose bound 31, 127 or 511')
    return [r for r in rows
            if r['provenance']['max_chain_value']<=limit and r['provenance']['max_visible_value']<=limit
            and (allow_distractors or not r['distractor_pointer_indices'])]


def training_rows(source=SOURCE_PATH,limit=127,*,allow_distractors=False):
    return _pick(_candidates(source)[1],limit,allow_distractors)


def first_three_observations(source=SOURCE_PATH,limit=127,*,allow_distractors=False):
    """Separate prefixes of ≥4-step records, never complete three-step tasks."""
    return _pick(_candidates(source,True)[1],limit,allow_distractors)


def _summary(rows):
    payload=json.dumps(sorted(r['text'] for r in rows),ensure_ascii=False,separators=(',',':')).encode()
    return {'rows':len(rows),'operation_triplets':dict(Counter(''.join(r['plan'][1::2]) for r in rows)),
            'texts_sha256':sha256(payload).hexdigest()}


def audit_source(source=SOURCE_PATH):
    n,normal,normal_reasons=_candidates(source)
    _,prefix,prefix_reasons=_candidates(source,True)
    return {'source':prior.SOURCE_URL,'source_sha256':prior.SOURCE_SHA256,'license_url':prior.LICENSE_URL,
            'split':'train','source_rows':n,'complete_rejections':dict(normal_reasons),
            'prefix_rejections':dict(prefix_reasons),'by_ceiling':{
                str(cap):{'complete_exactly_four_digits':_summary(_pick(normal,cap,False)),
                          'complete_with_up_to_four_distractors':_summary(_pick(normal,cap,True)),
                          'separate_longer_prefix_exactly_four_digits':_summary(_pick(prefix,cap,False)),
                          'separate_longer_prefix_with_up_to_four_distractors':_summary(_pick(prefix,cap,True))}
                for cap in LIMITS}}
