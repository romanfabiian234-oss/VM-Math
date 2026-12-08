"""TRAIN-only provenance for original GSM8K two-step integer operation plans.

Eligible rows are exact annotation replays, not independently verified
physical-role or event-order labels. Keep raw rows local. No held data.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

SOURCE_PATH=Path('/tmp/vm-gsm8k-official-train-3101c7d.jsonl')
SOURCE_SHA256='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
SOURCE_COMMIT='3101c7d5072418e28b9008a6636bde82a006892c'
SOURCE_URL=f'https://raw.githubusercontent.com/openai/grade-school-math/{SOURCE_COMMIT}/grade_school_math/data/train.jsonl'
LICENSE_URL=f'https://github.com/openai/grade-school-math/blob/{SOURCE_COMMIT}/LICENSE'
MARK=re.compile(r'<<([^<>]*)>>')
CALC=re.compile(r'\s*([0-9]+)\s*([+*\-])\s*([0-9]+)\s*=\s*([0-9]+)\s*')
FINAL=re.compile(r'####\s*([0-9]+)\s*\Z')
TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]",re.UNICODE)
# A conservative stop for attached numeral spelling; sentence punctuation
# followed by whitespace remains acceptable.
AMBIGUOUS=re.compile(r'[0-9][.,:/\-][0-9]|\b[a-zA-Z]+[0-9]|[0-9][a-zA-Z]+\b|(?<![0-9])-\s*[0-9]|[0-9]\s*[/∕⁄]\s*[0-9]')


def _apply(a,op,b):
    if op=='+':return a+b
    if op=='-':return a-b
    if op=='*':return a*b
    raise ValueError('operation not in pinned grammar')


def _read(source):
    blob=Path(source).read_bytes()
    if sha256(blob).hexdigest()!=SOURCE_SHA256:
        raise ValueError('refusing any input except pinned official GSM8K TRAIN')
    return [json.loads(line) for line in blob.splitlines()]


def _screen(raw,index):
    text,annot=raw['question'],raw['answer']
    spans=MARK.findall(annot)
    if len(spans)!=2 or annot.count('<<')!=2 or annot.count('>>')!=2:
        return 'not_exactly_two_calculator_spans',None
    m=[CALC.fullmatch(x) for x in spans]
    if not all(m):
        return 'not_binary_unsigned_integer_plus_minus_times',None
    a,o,b,c=m[0].groups(); d,p,e,f=m[1].groups()
    a,b,c,d,e,f=map(int,(a,b,c,d,e,f))
    if _apply(a,o,b)!=c or _apply(d,p,e)!=f:
        return 'calculator_arithmetic_invalid',None
    if d==c and e!=c:
        third=e
    elif e==c and d!=c and p in ('+','*'):
        third=d
    else:
        return 'second_step_lacks_unique_valid_prior_operand',None
    z=FINAL.search(annot)
    if z is None or int(z[1])!=f:
        return 'final_answer_not_equal_trace_integer',None
    if len({a,b,third})!=3:
        return 'three_source_values_not_distinct',None
    if AMBIGUOUS.search(text):
        return 'ambiguous_number_notation',None
    matches=list(TOKEN.finditer(text.lower()))
    numeric=[(i,m.start(),m.end(),int(m.group())) for i,m in enumerate(matches) if m.group().isdigit()]
    values=[v for _,_,_,v in numeric]
    if len(values)!=3:
        return 'not_exactly_three_visible_raw_digits',None
    if set(values)!={a,b,third}:
        return 'trace_values_not_unique_physical_tokens',None
    i,j,k=(values.index(v) for v in (a,b,third))
    plan=[i,o,j,p,k]
    assert _apply(_apply(values[i],o,values[j]),p,values[k])==f
    assert all(text[s:t].isascii() and text[s:t].isdigit() for _,s,t,_ in numeric)
    upper=max(a,b,c,d,e,f)
    row={'id':f'gsm8k-train-{index}','text':text,'plan':plan,'answer':f,'status':'unique',
         'numeric_token_indices':[u for u,_,_,_ in numeric],
         'numeric_char_spans':[[s,t] for _,s,t,_ in numeric],
         'provenance':{'source':'GSM8K','split':'train','commit':SOURCE_COMMIT,
                       'source_row_index':index,'max_trace_value':upper,
                       'author_trace_replayed':True,'semantics_independently_reviewed':False}}
    return None,row


def _candidates(source):
    loaded=_read(source); winners=[]; rejected=Counter(); seen=set()
    for i,r in enumerate(loaded):
        why,row=_screen(r,i)
        if why is not None:
            rejected[why]+=1
        elif row['text'] in seen:
            rejected['duplicate_exact_question']+=1
        else:
            winners.append(row); seen.add(row['text'])
    assert len(winners)+sum(rejected.values())==len(loaded)
    return loaded,winners,rejected


def training_rows(source=SOURCE_PATH,limit=127):
    """Unmodified raw text with exact annotation plans and physical pointers."""
    if type(limit) is not int or limit not in (31,127,511):
        raise ValueError('choose one preregistered limit 31, 127 or 511')
    _,rows,_=_candidates(source)
    return [r for r in rows if r['provenance']['max_trace_value']<=limit]


def audit_source(source=SOURCE_PATH):
    loaded,rows,rejected=_candidates(source)
    counts={}
    for width in (31,127,511):
        selection=[r for r in rows if r['provenance']['max_trace_value']<=width]
        text_bytes=json.dumps(sorted(r['text'] for r in selection),ensure_ascii=False,separators=(',',':')).encode()
        counts[str(width)]={
            'accepted':len(selection),
            'op_pair':dict(Counter(r['plan'][1]+r['plan'][3] for r in selection)),
            'texts_sha256':sha256(text_bytes).hexdigest(),
            'observed_max':max((r['provenance']['max_trace_value'] for r in selection),default=None),
        }
    return {'source':SOURCE_URL,'license':'MIT','license_source':LICENSE_URL,'split':'train',
            'source_sha256':SOURCE_SHA256,'source_rows':len(loaded),
            'rejections':dict(rejected),'unbounded_eligible':len(rows),'by_ceiling':counts,
            'notice':'Integer trace/physical digits only; not proof of word-problem semantics or accuracy outside executor bounds.'}
