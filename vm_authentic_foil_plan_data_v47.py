"""Real GSM8K TRAIN extra-mention census. No added noise or archived raw rows."""
from collections import Counter
from hashlib import sha256
import json

import vm_gsm8k_two_step_plan_data as source
from vm_gsm8k_one_step_supervision import _EXTRA_AMBIGUITY
import vm_authentic_pair_op_data_v41 as first_aux
import vm_authentic_continuation_op_data_v46 as no_foil

SOURCE_PATH=source.SOURCE_PATH


def _canon(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def _screen(raw,index):
    text,trace=raw['question'],raw['answer']
    spans=source.MARK.findall(trace)
    if len(spans)!=2 or trace.count('<<')!=2 or trace.count('>>')!=2:
        return 'not_exactly_two_calculator_spans',None
    m=[source.CALC.fullmatch(s) for s in spans]
    if not all(m):
        return 'not_simple_unsigned_integer_plus_minus_times',None
    a,p,b,c=m[0].groups();d,q,e,f=m[1].groups()
    a,b,c,d,e,f=map(int,(a,b,c,d,e,f))
    if source._apply(a,p,b)!=c or source._apply(d,q,e)!=f:
        return 'calculator_arithmetic_invalid',None
    if d==c and e!=c:
        third=e
    elif e==c and d!=c and q in ('+','*'):
        third=d
    else:
        return 'no_unique_next_use_of_prior_result',None
    final=source.FINAL.search(trace)
    if final is None or int(final[1])!=f:
        return 'final_marker_mismatch',None
    if len({a,b,third})!=3 or max(a,b,third,c,f)>127:
        return 'operands_repeated_or_trace_outside_127',None
    if source.AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text):
        return 'ambiguous_numeric_notation',None
    physical=first_aux._physical(text)
    if not 4<=len(physical)<=6 or len(source.TOKEN.findall(text.lower()))>192:
        return 'not_four_to_six_visible_safe_token_mentions',None
    digits=[v for _,_,_,v in physical]
    if any(digits.count(x)!=1 for x in (a,b,third)):
        return 'operand_does_not_map_to_unique_physical_digit',None
    i,j,k=(digits.index(v) for v in (a,b,third))
    other=[t for t in range(len(digits)) if t not in (i,j,k)]
    if any(digits[t] in (c,f) for t in other):
        return 'unused_visible_candidate_equals_intermediate_or_final',None
    assert source._apply(source._apply(digits[i],p,digits[j]),q,digits[k])==f
    assert all(text[l:r].isascii() and text[l:r].isdigit() for _,l,r,_ in physical)
    return None,{'id':f'gsm8k-train-{index}','text':text,'plan':[i,p,j,q,k],'answer':f,
                 'intermediate':c,'numeric_token_indices':[t for t,_,_,_ in physical],
                 'numeric_char_spans':[[l,r] for _,l,r,_ in physical],
                 'foil_pointers':other,'max_visible_value':max(digits),
                 'provenance':{'source':'GSM8K','split':'train','commit':source.SOURCE_COMMIT,
                               'source_row_index':index,'task_kind':'real_two_step_extra_mentions',
                               'extra_semantic_irrelevance_independently_verified':False}}


def _load(source_path):
    original=source._read(source_path)
    rejected=Counter(); extra=[]; seen=set()
    for i,row in enumerate(original):
        why,passed=_screen(row,i)
        if why is not None:
            rejected[why]+=1
        elif passed['text'] in seen:
            rejected['duplicate_exact_question']+=1
        else:
            seen.add(passed['text'])
            extra.append(passed)
    assert sum(rejected.values())+len(extra)==len(original)
    aux=first_aux.training_rows(source=source_path,limit=127)
    control=no_foil.training_rows(source=source_path)
    return extra,aux,control,rejected


def foil_rows(source_path=SOURCE_PATH,*,max_visible_mentions=6,require_v41_disjoint=True,
              all_visible_values_bounded=False):
    """Ephemeral rows; default explicitly excludes the known V41 auxiliary."""
    if type(max_visible_mentions) is not int or not 4<=max_visible_mentions<=6:
        raise ValueError('max_visible_mentions must be 4, 5, or 6')
    raw,aux,_,_=_load(source_path)
    aux_ids={r['id'] for r in aux}; aux_text={r['text'] for r in aux}
    return [r for r in raw if len(r['numeric_token_indices'])<=max_visible_mentions
            and (not all_visible_values_bounded or r['max_visible_value']<=127)
            and (not require_v41_disjoint or r['id'] not in aux_ids and r['text'] not in aux_text)]


def comparator_rows(source_path=SOURCE_PATH):
    """The original V46 no-foil comparator, not a new independent group."""
    return no_foil.training_rows(source=source_path)


def _signature(r):
    values=[int(r['text'][a:b]) for a,b in r['numeric_char_spans']]
    i,o,j,p,k=r['plan']
    return o,p,values[i],values[j],values[k]


def _summary(rows):
    return {
        'rows':len(rows),
        'op_pairs':dict(Counter(r['plan'][1]+r['plan'][3] for r in rows)),
        'mentions':dict(Counter(len(r['numeric_token_indices']) for r in rows)),
        'foil_positions':dict(Counter(str(k) for r in rows for k in r.get('foil_pointers',[]))),
        'foil_layouts':dict(Counter(','.join(map(str,r.get('foil_pointers',[]))) for r in rows)),
        'texts_sha256':sha256(_canon(sorted(r['text'] for r in rows))).hexdigest(),
    }


def audit_source(source_path=SOURCE_PATH):
    extra,aux,control,rejected=_load(source_path)
    exact_ids={r['id'] for r in aux}; exact_text={r['text'] for r in aux}
    ctrl_ids={r['id'] for r in control}; ctrl_text={r['text'] for r in control}
    disjoint=[r for r in extra if r['id'] not in exact_ids and r['text'] not in exact_text]
    n5=[r for r in extra if len(r['numeric_token_indices'])<=5]
    n5_clean=[r for r in disjoint if len(r['numeric_token_indices'])<=5]
    bounds=[r for r in extra if r['max_visible_value']<=127]
    ctrl_joint=Counter(r['plan'][1]+r['plan'][3] for r in control)
    foil_joint=Counter(r['plan'][1]+r['plan'][3] for r in n5)
    cshape=Counter(map(_signature,control))
    fshape=Counter(map(_signature,n5))
    return {
        'source':source.SOURCE_URL,'source_sha256':source.SOURCE_SHA256,'source_git':source.SOURCE_COMMIT,
        'split':'train','source_license':source.LICENSE_URL,'exclusive_rejections':dict(rejected),
        'cohorts':{
            'no_foil_V46_comparator':_summary(control),
            'all_source_foils_4_to_6_mentions':_summary(extra),
            'head_compatible_4_to_5_mentions':_summary(n5),
            'all_visible_values_also_127':_summary(bounds),
            'V41_disjoint_4_to_6_mentions':_summary(disjoint),
            'V41_disjoint_and_head_compatible_4_to_5_mentions':_summary(n5_clean),
        },
        'overlap_from_extra_candidates':{
            'V41_fixed_aux_rows':len(aux),'V41_exact_ids':sum(r['id'] in exact_ids for r in extra),
            'V41_exact_texts':sum(r['text'] in exact_text for r in extra),
            'V46_exact_ids':sum(r['id'] in ctrl_ids for r in extra),
            'V46_exact_texts':sum(r['text'] in ctrl_text for r in extra),
        },
        'matching_head_compatible_before_independence_gate':{
            'pairs_matched_only_by_ordered_op_pair':sum((ctrl_joint&foil_joint).values()),
            'joint_op_classes_matched':len(ctrl_joint&foil_joint),
            'pairs_matched_by_ordered_ops_and_actual_three_operand_values':sum((cshape&fshape).values()),
        },
        'limits':['Extra digits are unused by the original annotation, not proven semantically irrelevant.',
                  'A visible unused value equal to the intermediate or final is refused to avoid ambiguous provenance.',
                  'Exact mirrors only, no same-story matches or statistical matching claimed.',
                  'No held/TEST access, no raw publication and no synthetic noise.'],
    }
