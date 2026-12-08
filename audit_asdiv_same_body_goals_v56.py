"""Eval-only ASDiv same-body goal availability; aggregate receipts, no model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from time import process_time
from xml.etree import ElementTree as ET

import vm_asdiv_strict_two_step_evaluation as prior

SOURCE_PATH=prior.SOURCE_PATH
GSM_TRAIN=prior.GSM_TRAIN


def _sha_csvlike(values):
    payload=json.dumps(values,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return sha256(payload).hexdigest()


def _body_scope(records,key):
    groups=defaultdict(list)
    for r in records:
        if r['body']:groups[key(r['body'])].append(r)
    repeated=[g for g in groups.values() if len(g)>1]
    return groups,repeated


def _full_groups(records,key):
    grouped,repeated=_body_scope(records,key)
    alternatives=Counter(); failure=Counter(); notation=Counter()
    for group in repeated:
        for a,b in combinations(group,2):
            if prior._normal(a['question'])==prior._normal(b['question']):
                continue
            alternatives['different_normalized_question']+=1
            if a['original_answer'] is not None and b['original_answer'] is not None and a['original_answer']!=b['original_answer']:
                alternatives['different_scalar_author_answers']+=1
                if a['strict_reason'] is None and b['strict_reason'] is None:
                    alternatives['both_strict_endpoints']+=1
                else:
                    for r in (a,b):
                        if r['strict_reason'] is not None:
                            failure[r['strict_reason']]+=1
                            if r['strict_reason']=='unsupported_formula_notation':
                                notation['division_symbol']+=bool(re.search(r'[/÷]',r['formula']))
                                notation['letters']+=bool(re.search(r'[A-Za-z]',r['formula']))
                                notation['decimal_metadata']+=bool(re.search(r'[0-9]\.[0-9]',r['formula']))
            if (a['strict_reason'] is None)!=(b['strict_reason'] is None):
                alternatives['different_question_only_one_eligible_endpoint']+=1
    return {'body_groups':len(grouped),'repeated_body_groups':len(repeated),'goal_pairs':dict(alternatives),
            'strict_endpoint_failure_among_different_author_answers':dict(failure),
            'unsupported_formula_symbol_features_nonexclusive':dict(notation)}


def _strict_groups(records,allowed,key):
    eligible=[r for r in records if r[allowed] is None]
    groups,repeated=_body_scope(eligible,key)
    kinds=Counter()
    dig=[]
    for same in repeated:
        for a,b in combinations(same,2):
            if prior._normal(a['question'])==prior._normal(b['question']):
                kinds['same_normalized_question']+=1;continue
            kinds['different_normalized_question']+=1
            if a['row']['answer']==b['row']['answer']:
                kinds['same_verified_answer']+=1;continue
            # Both plans are structural author-tree parses, never search by answer.
            assert a['row']['plan']!=b['row']['plan']
            assert a['body_digits']==b['body_digits']
            kinds['distinct_verified_plan_and_answer']+=1
            dig.append(sorted((a['row']['id'],b['row']['id'])))
    return {'eligible_individual_rows':len(eligible),'body_groups':len(groups),
            'repeated_body_groups':len(repeated),'pair_counts':dict(kinds),
            'matched_pairs_id_sha256':_sha_csvlike(sorted(dig)),
            'accepted_text_sha256':_sha_csvlike(sorted(r['row']['text'] for r in eligible))}


def audit(source=SOURCE_PATH,train=GSM_TRAIN):
    now=process_time()
    blob=prior._read_pinned(source,prior.SOURCE_SHA)
    if re.search(rb'<!\s*(?:DOCTYPE|ENTITY)\b',blob,re.I):
        raise ValueError('unexpected XML declarations')
    train_raw=prior._read_pinned(train,prior.GSM_TRAIN_SHA)
    train_text=[json.loads(line)['question'] for line in train_raw.splitlines()]
    black={prior._normal(t) for t in train_text}
    masked={prior._normal(t,True) for t in train_text}
    records=[]
    for i,p in enumerate(ET.fromstring(blob).iter('Problem')):
        body,question=(p.findtext(k,'').strip() for k in ('Body','Question'))
        answer=prior.UNIT_ANSWER.fullmatch(p.findtext('Answer',''))
        why,row=prior._candidate(p,i)
        loose_reason=why
        if why is None:
            if prior._normal(row['text']) in black:
                loose_reason='gsm8k_train_exact_normalized_overlap'
            elif prior._normal(row['text'],True) in masked:
                loose_reason='gsm8k_train_digit_masked_overlap'
            elif any(row['numeric_char_spans'][k][1]>len(body) for k in row['plan'][::2]):
                loose_reason='required_operand_not_in_shared_body'
            elif len(row['numeric_char_spans'])!=len(re.findall(r'[0-9]+',body)):
                loose_reason='question_introduces_extra_numeric_inventory'
        strict_reason=loose_reason
        if strict_reason is None and row['raw_digit_count']!=3:
            strict_reason='extra_visible_digit'
        records.append({'body':body,'question':question,'original_answer':int(answer[1]) if answer else None,
                        'row':row,'strict_reason':strict_reason,'loose_reason':loose_reason,
                        'formula':p.findtext('Formula',''),
                        'body_digits':list(map(int,re.findall(r'[0-9]+',body)))})
    exact=lambda s:s
    forms={'exact_body':exact,'normalized_body':prior._normal}
    return {
        'ASDiv_source':prior.SOURCE_URL,'ASDiv_sha256':prior.SOURCE_SHA,'ASDiv_commit':prior.COMMIT,
        'license_scope':'CC BY-NC; offline non-commercial evaluation feasibility only, no fit or raw redistribution',
        'source_rows':len(records),'GSM8K_dedup_split':'TRAIN only','GSM_TRAIN_sha256':prior.GSM_TRAIN_SHA,
        'GSM_TRAIN_question_count':len(train_text),
        'GSM_TRAIN_overlap_exclusions':{k:sum(r['loose_reason']==k for r in records)
            for k in ('gsm8k_train_exact_normalized_overlap','gsm8k_train_digit_masked_overlap')},
        'all_source_body_availability':{label:_full_groups(records,key) for label,key in forms.items()},
        'strict_three_digits_shared_body':{label:_strict_groups(records,'strict_reason',key) for label,key in forms.items()},
        'secondary_allow_bounded_extra_digits_shared_body':{label:_strict_groups(records,'loose_reason',key) for label,key in forms.items()},
        'scope':['Both author formula and separate answer structurally verified; requires first result on left for subtraction.',
                 'Every used literal must be a unique physical body number. A question may not add numeric inventory.',
                 'Author scalar differences in unfiltered repeated bodies are not verified two-step twins.',
                 'No semantic/general paraphrase certification; no model execution, TRAIN use of ASDiv, TEST or raw output.'],
        'cpu_seconds':process_time()-now,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--train',type=Path,default=GSM_TRAIN)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.source,args.train),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
