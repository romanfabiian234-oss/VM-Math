"""Pinned SVAMP challenge eval-only strict two-operation feasibility. No raw export."""
import argparse
import ast
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from operator import add, mul, sub
from pathlib import Path
import re
from statistics import median
from time import process_time
from unicodedata import normalize

from vm_gsm8k_two_step_plan_data import AMBIGUOUS, SOURCE_PATH as GSM_TRAIN, SOURCE_SHA256 as TRAIN_SHA, TOKEN
from vm_gsm8k_one_step_supervision import _EXTRA_AMBIGUITY

SOURCE_PATH=Path('/tmp/vm-svamp-official-78e727.json')
SOURCE_SHA256='5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'
COMMIT='78e727689e1c1bebfc4be39c446898e8e10b0518'
SOURCE_URL=f'https://raw.githubusercontent.com/arkilpatel/SVAMP/{COMMIT}/SVAMP.json'
LICENSE_URL=f'https://github.com/arkilpatel/SVAMP/blob/{COMMIT}/LICENSE'
OPS={ast.Add:('+',add),ast.Sub:('-',sub),ast.Mult:('*',mul)}
LABEL_OP=dict(OPS.values())
LEX=re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
SERIAL_ZERO=re.compile(r'(?<![0-9.])([0-9]+)\.0+(?![0-9.])')


def _read(path,want):
    blob=Path(path).read_bytes()
    if sha256(blob).hexdigest()!=want:
        raise ValueError('unverified source')
    return blob


def _normalize(text,mask=False):
    tokens=LEX.findall(normalize('NFKC',text).casefold().replace('’',"'"))
    return ' '.join('numeral' if mask and t.isdigit() else t for t in tokens)


def _literal(node):
    return node.value if isinstance(node,ast.Constant) and type(node.value) is int and node.value>0 else None


def _formula(equation):
    # The original JSON serializes whole-valued author literals as e.g. 4.0.
    # Canonicalize exact trailing-zero metadata only, never non-integer form.
    if not isinstance(equation,str) or len(equation)>160:
        return 'unsupported_equation_notation',None
    normalized=SERIAL_ZERO.sub(r'\1',equation)
    if not re.fullmatch(r'[0-9()+*\-\s]+',normalized):
        return 'unsupported_equation_notation',None
    try:
        root=ast.parse(normalized.strip(),mode='eval').body
    except (ValueError,SyntaxError):
        return 'malformed_equation_ast',None
    if not isinstance(root,ast.BinOp) or type(root.op) not in OPS:
        return 'not_two_simple_binary_operations',None
    a,b=root.left,root.right
    if isinstance(a,ast.BinOp) and _literal(b) is not None:
        inner,nxt=a,_literal(b)
    elif isinstance(b,ast.BinOp) and _literal(a) is not None:
        if type(root.op) is ast.Sub:
            return 'right_nested_subtraction_not_left_chain',None
        inner,nxt=b,_literal(a)
    else:
        return 'not_two_simple_binary_operations',None
    x,y=_literal(inner.left),_literal(inner.right)
    if x is None or y is None or type(inner.op) not in OPS:
        return 'not_two_simple_binary_operations',None
    op,fn=OPS[type(inner.op)]; nxt_op,nxt_fn=OPS[type(root.op)]
    intermediate=fn(x,y); final=nxt_fn(intermediate,nxt)
    return None,(x,op,y,nxt_op,nxt,intermediate,final)


def _screen(row):
    why,cert=_formula(row.get('Equation'))
    if why:
        return why,None
    a,op,b,q,c,mid,answer=cert
    actual=row.get('Answer')
    if type(actual) not in (int,Decimal) or actual!=answer:
        return 'official_answer_disagrees',None
    if len({a,b,c})!=3:
        return 'operand_values_not_three_distinct',None
    if min(mid,answer)<0 or max(a,b,c,mid,answer)>127:
        return 'integer_execution_outside_0_127',None
    body,query=(row.get(k,'').strip() for k in ('Body','Question'))
    if not body or not query:
        return 'missing_body_or_question',None
    text=body+' '+query
    if AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text) or any(v.isdecimal() and not v.isascii() for v in text):
        return 'ambiguous_raw_numeric_notation',None
    seq=list(TOKEN.finditer(text.lower()))
    num=[(i,x.start(),x.end(),int(x.group())) for i,x in enumerate(seq) if x.group().isdigit()]
    values=[v for _,_,_,v in num]
    if not 3<=len(num)<=5 or len(seq)>192:
        return 'raw_slots_not_3_to_5_or_token_limit',None
    if any(values.count(v)!=1 for v in (a,b,c)):
        return 'operand_not_unique_visible_positive_digit',None
    if min(values)<1 or max(values)>127:
        return 'visible_slot_outside_positive_127',None
    i,j,k=(values.index(v) for v in (a,b,c))
    unused=[p for p in range(len(values)) if p not in (i,j,k)]
    if any(values[p] in (mid,answer) for p in unused):
        return 'unused_slot_matches_intermediate_or_answer',None
    assert all(text[l:r].isascii() and text[l:r].isdigit() for _,l,r,_ in num)
    assert LABEL_OP[q](LABEL_OP[op](values[i],values[j]),values[k])==answer
    return None,dict(id=row['ID'],body=body,question=query,text=text,plan=[i,op,j,q,k],answer=answer,depth=2,
                     intermediate=mid,token_count=len(seq),
                     numeric_token_indices=[u for u,_,_,_ in num],numeric_char_spans=[[l,r] for _,l,r,_ in num],
                     foil_pointers=unused,source_split='SVAMP_challenge_eval_only')


def _siblings(rows,normalized):
    groups=defaultdict(list)
    f=_normalize if normalized else lambda x:x
    for r in rows:
        groups[f(r['body'])].append(r)
    changed_goal=[]; changed_answer=[]
    for parent in groups.values():
        for a,b in combinations(parent,2):
            if f(a['question'])!=f(b['question']):
                changed_goal.append((a['id'],b['id']))
                if a['answer']!=b['answer']:
                    changed_answer.append((a['id'],b['id']))
    return {'body_groups':len(groups),'repeated_body_groups':sum(len(g)>1 for g in groups.values()),
            'different_goal_pairs':len(changed_goal),'different_goal_and_answer_pairs':len(changed_answer),
            'different_goal_and_answer_ids':changed_answer}


def cohort(source=SOURCE_PATH,train=GSM_TRAIN):
    """Return memory-only eligible rows and a content-free evaluation-scope receipt."""
    start=process_time()
    orig=json.loads(_read(source,SOURCE_SHA256),parse_float=Decimal)
    train_questions=[json.loads(line)['question'] for line in _read(train,TRAIN_SHA).splitlines()]
    exact={_normalize(x) for x in train_questions}
    masked={_normalize(x,True) for x in train_questions}
    chosen=[]; removed=Counter(); seen=set(); ids=set()
    for record in orig:
        identifier=record.get('ID')
        if not isinstance(identifier,str) or not identifier or identifier in ids:
            removed['duplicate_or_invalid_source_ID']+=1; continue
        ids.add(identifier)
        why,row=_screen(record)
        if why:
            removed[why]+=1; continue
        key=_normalize(row['text'])
        if key in exact:
            removed['GSM8K_TRAIN_exact_normalized_overlap']+=1
        elif _normalize(row['text'],True) in masked:
            removed['GSM8K_TRAIN_digit_masked_overlap']+=1
        elif key in seen:
            removed['SVAMP_exact_normalized_duplicate']+=1
        else:
            seen.add(key)
            chosen.append(row)
    assert len(chosen)+sum(removed.values())==len(orig)
    lengths=[r['token_count'] for r in chosen]
    summary={
        'source':SOURCE_URL,'source_sha256':SOURCE_SHA256,'source_commit':COMMIT,'license':LICENSE_URL,
        'source_rows':len(orig),'split':'author challenge EVAL ONLY, never fit',
        'gsm8k_filter_split':'TRAIN only','gsm8k_train_sha256':TRAIN_SHA,'gsm8k_train_question_count':len(train_questions),
        'rows':len(chosen),'without_extra_digits':sum(not r['foil_pointers'] for r in chosen),
        'with_extra_digits':sum(bool(r['foil_pointers']) for r in chosen),
        'raw_numeric_count':dict(Counter(len(r['numeric_token_indices']) for r in chosen)),
        'ordered_operations':dict(Counter(''.join(r['plan'][1::2]) for r in chosen)),
        'pointer_orders':dict(Counter(''.join(map(str,r['plan'][::2])) for r in chosen)),
        'token_count':{'min':min(lengths),'median':median(lengths),'max':max(lengths)} if lengths else None,
        'normalized_overlaps_removed':{k:removed[k] for k in ('GSM8K_TRAIN_exact_normalized_overlap',
                                       'GSM8K_TRAIN_digit_masked_overlap','SVAMP_exact_normalized_duplicate')},
        'exclusive_rejections':dict(removed),
        'exact_body_alternate_goal':_siblings(chosen,False),
        'normalized_body_alternate_goal':_siblings(chosen,True),
        'accepted_text_sha256':sha256(json.dumps(sorted(r['text'] for r in chosen),ensure_ascii=False,
                                                  separators=(',',':')).encode()).hexdigest(),
        'target_sha256':sha256(json.dumps([(r['id'],r['plan'],r['answer']) for r in chosen],
                                          separators=(',',':')).encode()).hexdigest(),
        'limits':['Exact .0 author equation metadata becomes integer; visible decimal prose remains excluded.',
                  'Annotation and pointer provenance only; no independent semantic solve claimed.',
                  'Exact normalized/masked dedup against pinned GSM8K TRAIN does not detect broader paraphrase.',
                  'No upstream raw text output, fitting or model scoring.'],
        'cpu_seconds':process_time()-start}
    return chosen,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--train',type=Path,default=GSM_TRAIN)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    _,report=cohort(a.source,a.train)
    a.out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
