"""TRAIN-only first-calculation operand pairs on the pinned official GSM8K source."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from operator import add, mul, sub
from pathlib import Path
import re

import vm_gsm8k_one_step_supervision as first
from vm_gsm8k_two_step_plan_data import TOKEN, SOURCE_COMMIT, SOURCE_SHA256, SOURCE_URL, LICENSE_URL

SOURCE_PATH=first.SOURCE_PATH
OP={'+':add,'-':sub,'*':mul}
BREAK=re.compile(r'([.!?])(?:["’”\)]*)\s+')
SHORT=r'(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|fig)'


def _boundaries(text):
    """Conservative lightweight sentence breaks, an offline descriptive statistic."""
    found=[]
    for m in BREAK.finditer(text):
        if m[1]=='.':
            stem=re.search(r'\b([A-Za-z]+)$',text[:m.start()])
            if stem and (re.fullmatch(SHORT,stem[1],re.I) or len(stem[1])==1):
                continue
        found.append(m.end())
    return found


def _physical(text):
    tokens=list(TOKEN.finditer(text.lower()))
    return [(i,m.start(),m.end(),int(m.group())) for i,m in enumerate(tokens) if m.group().isdigit()]


def first_plan_matches(prediction,row):
    """Exact physical plan, modulo commutation only for addition/multiplication."""
    if not isinstance(prediction,(list,tuple)) or len(prediction)!=3:
        return False
    i,op,j=prediction
    if type(i) is not int or type(j) is not int or not isinstance(op,str) or op not in OP:
        return False
    return [i,op,j] in row['first_plan_targets']


def training_rows(source=SOURCE_PATH,limit=127):
    """Same raw contexts as V24; augment only the private operand/operator targets."""
    if sha256(Path(source).read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise ValueError('not the pinned verified GSM8K TRAIN source')
    data=first.first_calculation_observations(source=source,limit=limit)
    result=[]
    for row in data:
        text=row['text']
        physical=_physical(text)
        assert [i for i,_,_,_ in physical]==row['numeric_token_indices']
        assert [[p,q] for _,p,q,_ in physical]==row['numeric_char_spans']
        assert all(text[p:q].isascii() and text[p:q].isdigit() for _,p,q,_ in physical)
        i,op,j=row['plan']
        assert type(i) is int and type(j) is int and i!=j and op in OP
        vals=[v for _,_,_,v in physical]
        a,b=vals[i],vals[j]
        assert a!=b and vals.count(a)==vals.count(b)==1
        assert OP[op](a,b)==row['observed_step_result']
        assert row['provenance']['task_kind']=='multistep_first_calculation_aux_only'
        assert row['provenance']['next_annotation_replayed'] and not row['provenance']['final_answer_used']
        pairs=[[i,j],[j,i]] if op in ('+','*') else [[i,j]]
        result.append(dict(row,ordered_operands=[i,j],operator=op,pair_targets=pairs,
                           first_plan_targets=[[x,op,y] for x,y in pairs]))
        assert first_plan_matches(row['plan'],result[-1])
        assert first_plan_matches([j,op,i],result[-1])==(op in ('+','*'))
    assert len(result)==len({r['text'] for r in result})==len({r['id'] for r in result})
    return result


def audit_source(source=SOURCE_PATH,limit=127):
    rows=training_rows(source=source,limit=limit)
    split=Counter(); op_counts=Counter(); ambiguity=Counter()
    ord_distance=Counter(); target_count=Counter()
    for r in rows:
        physical=_physical(r['text'])
        i,j=r['ordered_operands']; op=r['operator']
        vals=[v for _,_,_,v in physical]
        lo,hi=sorted((physical[i][1],physical[j][1]))
        breaks=_boundaries(r['text'])
        crosses=any(lo<b<=hi for b in breaks)
        split[f'{op}:cross_sentence' if crosses else f'{op}:same_sentence']+=1
        op_counts[op]+=1
        target_count[op]+=len(r['first_plan_targets'])
        ord_distance[abs(physical[i][0]-physical[j][0])]+=1
        expected=r['observed_step_result']
        valid={tuple(p) for p in r['first_plan_targets']}
        collisions=[(a,s,b) for a,b in permutations(range(len(vals)),2) for s,fn in OP.items()
                    if fn(vals[a],vals[b])==expected and (a,s,b) not in valid]
        if collisions:
            ambiguity[op]+=1
    canon=lambda o: json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return {
        'source':SOURCE_URL,'source_sha256':SOURCE_SHA256,'source_commit':SOURCE_COMMIT,'license_url':LICENSE_URL,
        'split':'train','task_kind':'multistep_first_calculation_aux_only','limit':limit,'count':len(rows),
        'operators':dict(op_counts),'valid_ordered_targets':dict(target_count),
        'sentence_split_by_op':dict(split),'min_operator_token_distance':min(ord_distance,default=None),
        'max_operator_token_distance':max(ord_distance,default=None),
        'first_result_has_other_visible_arithmetic_program_by_op_offline_only':dict(ambiguity),
        'accepted_text_sha256':sha256(canon(sorted(r['text'] for r in rows))).hexdigest(),
        'target_sha256':sha256(canon([(r['id'],r['first_plan_targets']) for r in rows])).hexdigest(),
        'limits':['Annotation replay and physical pointers only; natural-language role semantics not independently certified.',
                  'Sentence heuristic is descriptive, not a filter; abbreviations may still affect it.',
                  'Matching an arithmetic result is never a labeling or plan-equivalence criterion.',
                  'No TEST or held rows; no raw text archival or publication.'],
    }
