"""Pinned GSM8K TRAIN two-operation continuation receipts. No fitting or TEST."""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from operator import add, mul, sub

import vm_gsm8k_two_step_plan_data as source
from vm_authentic_pair_op_data_v41 import _boundaries, _physical

SOURCE_PATH=source.SOURCE_PATH
OP={'+':add,'-':sub,'*':mul}


def _canonical_json(objects):
    return json.dumps(objects,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def _first_key(a,op,b):
    if op in ('+','*') and a>b:
        a,b=b,a
    return a,op,b


def _prefix_key(text,physical,initial,first,second):
    endpoint=max(physical[initial][2],physical[first][2])
    start_third=physical[second][1]
    boundary=next((cut for cut in _boundaries(text) if cut>=endpoint),None)
    if boundary is None or boundary>start_third:
        return None
    # Exact normalized first-context text, not a lexical or numeric guess.
    return ' '.join(text[:boundary].replace('’',"'").casefold().split())


def training_receipts(source_path=SOURCE_PATH,limit=127):
    """Return private derived author-trace receipts; no public export."""
    originals=source._read(source_path)
    selected=source.training_rows(source=source_path,limit=limit)
    receipts=[]
    for row in selected:
        idx=row['provenance']['source_row_index']
        raw=originals[idx]; assert raw['question']==row['text']
        markers=source.MARK.findall(raw['answer']); assert len(markers)==2
        pieces=[source.CALC.fullmatch(m) for m in markers]
        assert all(pieces)
        a,op,b,intermediate=pieces[0].groups(); x,op2,y,expected=pieces[1].groups()
        a,b,intermediate,x,y,expected=map(int,(a,b,intermediate,x,y,expected))
        assert ((x==intermediate)!=(y==intermediate))
        next_operand=y if x==intermediate else x
        assert x==intermediate or op2 in ('+','*')
        assert OP[op](a,b)==intermediate and OP[op2](intermediate,next_operand)==expected
        ii,oo,jj,qq,kk=row['plan']; assert oo==op and qq==op2 and len({ii,jj,kk})==3
        text=row['text']
        physical=_physical(text)
        assert [k for k,_,_,_ in physical]==row['numeric_token_indices']
        assert [[i,j] for _,i,j,_ in physical]==row['numeric_char_spans']
        values=[v for _,_,_,v in physical]
        assert [values[i] for i in (ii,jj,kk)]==[a,b,next_operand]
        assert all(values.count(v)==1 for v in (a,b,next_operand))
        assert expected==row['answer'] and 0<=intermediate<=limit and 0<=expected<=limit
        bounds=_boundaries(text)
        sentence=[bisect_right(bounds,physical[i][1]) for i in (ii,jj,kk)]
        relation=('outside_both_first_operand_sentences' if sentence[2] not in sentence[:2] else
                  'same_sentence_as_both_first_operands' if len(set(sentence))==1 else
                  'shares_one_of_two_first_operand_sentences')
        prefix=_prefix_key(text,physical,ii,jj,kk)
        receipts.append(dict(row,first_calculation={'physical_pair':[ii,jj],'operator':op,'result':intermediate},
                             continuation={'physical_pointer':kk,'operator':op2,'verified_result':expected},
                             receipt={'first_arithmetic_key':list(_first_key(a,op,b)),
                                      'continuation_arithmetic_key':[op2,next_operand],
                                      'operand_sentence_ordinals':sentence,'second_operand_sentence_relation':relation,
                                      'first_context_exact_sha256':sha256(prefix.encode()).hexdigest() if prefix else None}))
    assert len(receipts)==len(selected)
    return receipts


def _forks(groups):
    effects=[g for g in groups.values() if len({tuple(r['receipt']['continuation_arithmetic_key']) for r in g})>1]
    operators=[g for g in groups.values() if len({r['continuation']['operator'] for r in g})>1]
    return {'keys':len(groups),'repeated_keys':sum(len(g)>1 for g in groups.values()),
            'keys_with_alternative_continuation_arithmetic':len(effects),
            'rows_under_alternative_continuation_keys':sum(map(len,effects)),
            'keys_with_different_second_operator':len(operators),
            'rows_under_different_second_operator_keys':sum(map(len,operators))}


def audit_source(source_path=SOURCE_PATH,limit=127):
    rows=training_receipts(source_path=source_path,limit=limit)
    arithmetic=defaultdict(list); exact_prefix=defaultdict(list); relation=Counter(); relation_by_op=Counter()
    for r in rows:
        key=tuple(r['receipt']['first_arithmetic_key'])
        prefix=r['receipt']['first_context_exact_sha256']
        arithmetic[key].append(r)
        if prefix is not None:
            exact_prefix[(key,prefix)].append(r)
        role=r['receipt']['second_operand_sentence_relation']; op=r['continuation']['operator']
        relation[role]+=1
        relation_by_op[f'{op}:{role}']+=1
    checksum=sha256(_canonical_json([(r['id'],r['plan'],r['first_calculation'],r['continuation']) for r in rows])).hexdigest()
    return {
        'source':source.SOURCE_URL,'source_sha256':source.SOURCE_SHA256,'source_commit':source.SOURCE_COMMIT,
        'source_license':source.LICENSE_URL,'split':'train','limit':limit,'rows':len(rows),
        'first_operations':dict(Counter(r['first_calculation']['operator'] for r in rows)),
        'continuation_operations':dict(Counter(r['continuation']['operator'] for r in rows)),
        'second_operand_sentence_relation':dict(relation),
        'second_operand_sentence_relation_by_operator':dict(relation_by_op),
        'arithmetic_only_candidate_forks':_forks(arithmetic),
        'shared_first_context_candidate_forks':_forks(exact_prefix),
        'first_context_eligible_rows':sum(map(len,exact_prefix.values())),
        'receipt_sha256':checksum,
        'accepted_text_sha256':sha256(_canonical_json(sorted(r['text'] for r in rows))).hexdigest(),
        'limits':['Numerical prefix equality is not a same-story semantic contrast.',
                  'Strict shared context means identical normalized text through both first operands in a sentence that ends '
                  'before the third operand, plus same first arithmetic key. It is only a candidate for manual verification.',
                  'Sentence segmentation is descriptive and abbreviation-aware, not a semantic label.',
                  'Operations/pointers come from author markup, never inferred from coincidentally matching a final answer.',
                  'No TEST, held data, scoring, fitting, or raw publication.'],
    }
