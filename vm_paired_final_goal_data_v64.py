"""Counterbalanced original synonym replacements over the exact V61 rows."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random
import re

import vm_paired_final_goal_data_v61 as base
from vm_gsm8k_two_step_plan_data import TOKEN

DIGIT=re.compile(r'[0-9]+')
DOMAINS=(
    ('moisture',('soggy','parched'),('wet carrier','dry carrier'),
     ('packet','supply packet','indoor supply packet')),
    ('light',('illuminated','unlit'),('bright locker','dark locker'),
     ('cabinet','display cabinet','hall display cabinet')),
    ('cover',('wrapped','bare'),('covered package','uncovered package'),
     ('parcel','gift parcel','front gift parcel')),
    ('sound',('muted','noisy'),('quiet booth','loud booth'),
     ('stall','market stall','indoor market stall')),
    ('hue',('amber','violet'),('orange packet','purple packet'),
     ('case','storage case','back storage case')),
    ('surface',('silky','gritty'),('smooth shell','rough shell'),
     ('crate','sample crate','side sample crate')),
)


def _seed(*keys):
    return int.from_bytes(sha256('/'.join(map(str,keys)).encode()).digest()[:16],'big')


def _boundary(name):
    return r'(?<![A-Za-z])'+re.escape(name)+r'(?![A-Za-z])'


def _digit_token_inventory(text):
    return [(i,t) for i,t in enumerate(TOKEN.findall(text.lower())) if DIGIT.fullmatch(t)]


def _replace(text,map_):
    if len(set(map_.values()))!=len(map_):
        raise ValueError('replacement must be invertible')
    regex=re.compile('|'.join(_boundary(x) for x in sorted(map_,key=len,reverse=True)))
    hits=Counter(m.group() for m in regex.finditer(text))
    assert hits=={s:1 for s in map_}
    result=regex.sub(lambda m:map_[m.group()],text)
    return result


def _body_referent(domain,side,old):
    _,adjectives,_,tails=domain
    tokens=len(TOKEN.findall(old.lower()))
    if not 2<=tokens<=4:
        raise ValueError('unexpected original referent token width')
    phrase=adjectives[side]+' '+tails[tokens-2]
    assert len(TOKEN.findall(phrase))==tokens
    return phrase


def _assign(rows,seed):
    groups=defaultdict(list)
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['parent']==b['parent'] and a['operation']==b['operation']
        assert a['prefix_is_left']==b['prefix_is_left'] and a['body']==b['body']
        key=a['operation'],bool(a['prefix_is_left']) if a['operation']=='sub' else None
        shape=(len(DIGIT.findall(a['body'])),min(a['final_number_index'],b['final_number_index']),
              max(a['final_number_index'],b['final_number_index']))
        groups[key].append((shape,_seed('v64-rank-stratum',seed,a['parent']),a['parent']))
    assigned={}
    for key,group in groups.items():
        order=list(DOMAINS)
        Random(_seed('v64-domain-cycle',seed,*key)).shuffle(order)
        for i,(_,_,parent) in enumerate(sorted(group)):
            assigned[parent]=order[i%len(order)]
    return assigned


def _rows(seed,parents,split):
    source=(base.training_rows if split=='train' else base.development_rows)(seed,parents)
    assign=_assign(source,seed)
    rows=[]
    for a,b in zip(source[::2],source[1::2],strict=True):
        pair=(a,b)
        domain=assign[a['parent']]
        name,adjs,aliases,_=domain
        swap=_seed('v64-alias-side',seed,a['parent'])%2
        slots=tuple((i+swap)%2 for i in (0,1))
        old_body=[r['provenance']['body_referent'] for r in pair]
        old_questions=[r['provenance']['question_referent'] for r in pair]
        body_words=[_body_referent(domain,k,old) for k,old in zip(slots,old_body,strict=True)]
        question_words=[aliases[k] for k in slots]
        assert len({x.split()[0] for x in body_words})==len(set(question_words))==2
        assert all(n not in a['body'] for n in body_words)
        body=_replace(a['body'],dict(zip(old_body,body_words,strict=True)))
        assert _replace(body,dict(zip(body_words,old_body,strict=True)))==a['body']
        assert _digit_token_inventory(body)==_digit_token_inventory(a['body'])
        adapted=[]
        for i,old in enumerate(pair):
            q=_replace(old['question'],{old_questions[i]:question_words[i]})
            assert _replace(q,{question_words[i]:old_questions[i]})==old['question']
            assert all(n not in q for n in body_words)
            prompt=body+' '+q
            assert _digit_token_inventory(prompt)==_digit_token_inventory(old['prompt'])
            adjusted=dict(old,body=body,question=q,prompt=prompt,family=name,
                          provenance=dict(old['provenance'],v61_family=old['family'],v64_domain=name,
                                          body_referent=body_words[i],question_referent=question_words[i]))
            adapted.append(adjusted)
        assert base.validate_pair(*adapted)
        rows.extend(adapted)
    assert [r['id'] for r in rows]==[r['id'] for r in source]
    assert [r['parent'] for r in rows]==[r['parent'] for r in source]
    assert len({r['prompt'] for r in rows})==len(rows)
    return rows


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=48):
    return _rows(seed,parents,'dev')


def audit(seed,parents=216):
    rows=training_rows(seed,parents)
    dim=defaultdict(Counter)
    ranks=defaultdict(Counter)
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        op=a['operation'];side='left' if a['prefix_is_left'] else 'right'
        dim[a['family']][op]+=1
        if op=='sub':dim[a['family']]['sub:'+side]+=1
        w=len(DIGIT.findall(a['body']))
        for r in (a,b):
            ranks[r['family']][f'{w}:{r["final_number_index"]}']+=1
    hash_=lambda x:sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    return {
      'parents':parents,'rows':len(rows),'parents_by_op_and_subtraction_side_per_alias_family':
                       {f:dict(c) for f,c in sorted(dim.items())},
      'target_slot_counts_by_width_per_alias_family':{f:dict(c) for f,c in sorted(ranks.items())},
      'source_label_sha256':hash_([(r['id'],r['prefix_value'],r['final_number_index'],r['operation'],
                                 r['prefix_is_left'],r['expected']) for r in rows]),
      'row_sha256':hash_(rows),
      'same_absolute_digit_token_indices':True,
      'limit':'Replacement widths match tokenizer tokens. Character offsets may change with synonym lengths.',
    }
