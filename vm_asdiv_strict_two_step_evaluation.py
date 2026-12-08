"""Non-commercial offline evaluation feasibility on pinned author ASDiv.

Neither raw rows nor this annotation source are offered for training or
redistribution. A structural formula audit does not certify prose semantics.
"""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from operator import add, mul, sub
from pathlib import Path
import re
import time
from unicodedata import normalize
from xml.etree import ElementTree as ET

from vm_gsm8k_two_step_plan_data import AMBIGUOUS, TOKEN, SOURCE_PATH as GSM_TRAIN, SOURCE_SHA256 as GSM_TRAIN_SHA
from vm_gsm8k_one_step_supervision import _EXTRA_AMBIGUITY

SOURCE_PATH=Path('/tmp/vm-asdiv-pinned-55790.xml')
SOURCE_SHA='ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929'
COMMIT='55790e5270bb91ccfa5053194b25732534696b50'
SOURCE_URL=f'https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/{COMMIT}/dataset/ASDiv.xml'
RELEASE_URL=f'https://github.com/chaochun/nlu-asdiv-dataset/tree/{COMMIT}'
GSM_TEST=Path('/tmp/vm-gsm8k-official-test-3101c7d.jsonl')
GSM_TEST_SHA='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
OP={ast.Add:('+',add),ast.Sub:('-',sub),ast.Mult:('*',mul)}
UNIT_ANSWER=re.compile(r'\s*([0-9]+)(?:\s*\([^()]{1,80}\))?\s*')
LEX=re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def _read_pinned(path,want):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=want:
        raise ValueError('unpinned input')
    return raw


def _normal(text,mask=False):
    out=LEX.findall(normalize('NFKC',text).casefold().replace('’',"'"))
    return ' '.join('numeral' if mask and t.isdigit() else t for t in out)


def _blacklist(train,test):
    known=set(); masked=set()
    cardinal={}
    for key,path,digest in (('train',train,GSM_TRAIN_SHA),('test',test,GSM_TEST_SHA)):
        # Questions only for exclusion. No reference answers, training or metrics.
        questions=[json.loads(line)['question'] for line in _read_pinned(path,digest).splitlines()]
        cardinal[key]=len(questions)
        known.update(_normal(text) for text in questions)
        masked.update(_normal(text,mask=True) for text in questions)
    return known,masked,cardinal


def _integer(n):
    return n.value if isinstance(n,ast.Constant) and type(n.value) is int and n.value>=0 else None


def _plan_tree(formula):
    basic=formula.translate(str.maketrans({'×':'*','−':'-'}))
    if len(basic)>128 or basic.count('=')!=1 or not re.fullmatch(r'[0-9+*()=\-\s]+',basic):
        return 'unsupported_formula_notation',None
    lhs,rhs=map(str.strip,basic.split('='))
    if not re.fullmatch(r'[0-9]+',rhs):
        return 'rhs_not_scalar_unsigned_integer',None
    try:
        node=ast.parse(lhs,mode='eval').body
    except (SyntaxError,ValueError):
        return 'orphan_or_invalid_formula',None
    if not isinstance(node,ast.BinOp) or type(node.op) not in OP:
        return 'not_two_binary_operations',None
    left,right=node.left,node.right
    if isinstance(left,ast.BinOp) and _integer(right) is not None:
        inner,outer_num=left,_integer(right)
    elif isinstance(right,ast.BinOp) and _integer(left) is not None:
        if type(node.op) is ast.Sub:
            return 'root_right_nested_subtraction_cannot_be_left_chain',None
        inner,outer_num=right,_integer(left)
    else:
        return 'not_two_binary_operations',None
    a,b=_integer(inner.left),_integer(inner.right)
    if a is None or b is None or type(inner.op) not in OP:
        return 'inner_not_simple_binary_integer_operation',None
    op,fn=OP[type(inner.op)]
    op2,fn2=OP[type(node.op)]
    intermediate=fn(a,b); final=fn2(intermediate,outer_num)
    if final!=int(rhs):
        return 'formula_rhs_mismatch',None
    return None,(a,op,b,op2,outer_num,intermediate,final)


def _candidate(item,qid):
    body,ask=(item.findtext(name,'').strip() for name in ('Body','Question'))
    if not body or not ask:
        return 'missing_body_or_question',None
    reason,formed=_plan_tree(item.findtext('Formula',''))
    if reason is not None:
        return reason,None
    a,o,b,t,c,mid,final=formed
    answer=UNIT_ANSWER.fullmatch(item.findtext('Answer',''))
    if answer is None or int(answer[1])!=final:
        return 'separate_official_answer_mismatch',None
    if len({a,b,c})!=3:
        return 'formula_operands_not_distinct',None
    if min(mid,final)<0 or max(a,b,c,mid,final)>127:
        return 'numeric_execution_bound',None
    text=body+' '+ask
    if AMBIGUOUS.search(text) or _EXTRA_AMBIGUITY.search(text) or any(x.isdecimal() and not x.isascii() for x in text):
        return 'ambiguous_visible_digit_notation',None
    tokens=list(TOKEN.finditer(text.lower()))
    nums=[(i,m.start(),m.end(),int(m.group()))
          for i,m in enumerate(tokens) if m.group().isdigit()]
    vs=[v for _,_,_,v in nums]
    if not 3<=len(nums)<=6 or len(tokens)>192:
        return 'unsupported_visible_text_shape',None
    if max(vs)>127:
        return 'extra_visible_value_exceeds_127',None
    if any(vs.count(x)!=1 for x in (a,b,c)):
        return 'source_literal_not_unique_visible_token',None
    i,j,k=(vs.index(x) for x in (a,b,c))
    f={label:fn for label,fn in OP.values()}
    assert f[t](f[o](vs[i],vs[j]),vs[k])==final
    assert all(text[left:right].isascii() and text[left:right].isdigit() for _,left,right,_ in nums)
    return None,{'id':f'asdiv-strict-{qid}','text':text,'plan':[i,o,j,t,k],'answer':final,
                 'numeric_token_indices':[n for n,_,_,_ in nums],
                 'numeric_char_spans':[[l,r] for _,l,r,_ in nums],
                 'raw_digit_count':len(nums),'intermediate':mid,
                 'provenance':'author_ASDiv_noncommercial_offline_evaluation_only'}


def _summarize(rows):
    canonical=json.dumps(sorted(r['text'] for r in rows),ensure_ascii=False,separators=(',',':')).encode()
    return {'rows':len(rows),'op_pairs':dict(Counter(r['plan'][1]+r['plan'][3] for r in rows)),
            'pointer_orders':dict(Counter(''.join(map(str,r['plan'][::2])) for r in rows)),
            'raw_digit_counts':dict(Counter(r['raw_digit_count'] for r in rows)),
            'accepted_text_sha256':sha256(canonical).hexdigest()}


def feasibility(source=SOURCE_PATH,gsm_train=GSM_TRAIN,gsm_test=GSM_TEST):
    """Return (summary, eval-only local rows); do not redistribute rows."""
    start=time.process_time()
    raw=_read_pinned(source,SOURCE_SHA)
    if re.search(rb'<!\s*(?:DOCTYPE|ENTITY)\b',raw,re.I):
        raise ValueError('unexpected XML declaration')
    black,masked,counts=_blacklist(gsm_train,gsm_test)
    seen=set(); chosen=[]; rejects=Counter(); total=0
    for i,problem in enumerate(ET.fromstring(raw).iter('Problem')):
        total+=1
        reason,row=_candidate(problem,i)
        if reason is not None:
            rejects[reason]+=1
            continue
        exact=_normal(row['text'])
        mask=_normal(row['text'],mask=True)
        if exact in black:
            rejects['gsm8k_exact_normalized_overlap']+=1
        elif mask in masked:
            rejects['gsm8k_digit_masked_normalized_overlap']+=1
        elif exact in seen:
            rejects['asdiv_normalized_duplicate']+=1
        else:
            seen.add(exact)
            chosen.append(row)
    strict=[r for r in chosen if r['raw_digit_count']==3]
    assert total==sum(rejects.values())+len(chosen)
    summary={'source':SOURCE_URL,'release':RELEASE_URL,'source_sha256':SOURCE_SHA,
             'license_scope':'CC BY-NC; offline non-commercial evaluation only, no raw redistribution or training',
             'source_rows':total,'gsm8k_exclusion_questions':counts,'gsm8k_sha256':{'train':GSM_TRAIN_SHA,'test':GSM_TEST_SHA},
             'results':{'exact_three_digits':_summarize(strict),'three_to_six_digits':_summarize(chosen)},
             'exclusive_rejections':dict(rejects),
             'limitations':['Formula structure and digit provenance do not independently validate story semantics.',
                            'Normalized overlap filters discard verbatim lexical matches, with and without digits. They do not rule out paraphrase overlap.',
                            'ASDiv previously used elsewhere in the project; this slice is not claimed globally unseen.',
                            'Up to three additional raw numeric mentions are not proven semantically irrelevant.'],
             'cpu_seconds':time.process_time()-start}
    return summary,strict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--gsm-train',type=Path,default=GSM_TRAIN)
    p.add_argument('--gsm-test',type=Path,default=GSM_TEST)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--private-rows',type=Path)
    a=p.parse_args()
    if a.private_rows is not None and Path('/tmp') not in a.private_rows.resolve().parents:
        p.error('raw evaluation rows must stay under /tmp')
    summary,rows=feasibility(a.source,a.gsm_train,a.gsm_test)
    a.out.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    if a.private_rows is not None:
        a.private_rows.write_text(json.dumps({'rows':rows},separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
