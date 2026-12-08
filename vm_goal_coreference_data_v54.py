"""Original V51 literal goals plus source-checked synthetic indirect queries."""
from collections import Counter
from hashlib import sha256
import json
from operator import add, mul, sub
import re

import vm_same_body_goal_pair_data_v51 as original

DIGIT=re.compile(r'[0-9]+')
HEADER=re.compile(r'\bThe ([^.!?]+?) and the ([^.!?]+?) are alternative outcomes; only the chosen route runs\.',re.I)
OP={'+':add,'-':sub,'*':mul}
SOURCES=('alternative_list','instruction_print_order')
ORDINALS=(('first','second'),('earlier','later'),('before the other','after the other'))


def _name(alias):
    return re.compile(r'(?<![A-Za-z])'+re.escape(alias)+r'(?![A-Za-z])',re.I)


def _resolve_body(body,early):
    matches=list(HEADER.finditer(body))
    assert len(matches)==1
    header=list(matches[0].groups())
    assert len({s.casefold() for s in header})==2
    instruction={}
    anchor='at its opening' if early else 'after the common change'
    for alias in header:
        pattern=r'\bIf the '+re.escape(alias)+r' is chosen, '+anchor+r'\b'
        hits=list(re.finditer(pattern,body,re.I))
        assert len(hits)==1
        instruction[alias]=hits[0].start()
    assert len(set(instruction.values()))==2
    ordered=sorted(header,key=instruction.__getitem__)
    return header,ordered


def _literal_goal(query,aliases):
    seen=[alias for alias in aliases if _name(alias).search(query)]
    assert len(seen)==1
    alias=seen[0]
    pat=re.escape(alias)
    frames=(
        rf'If the {pat} runs, how many (.+?) are on the closing record\?',
        rf'What would the ending count of (.+?) be on the route through the {pat}\?',
        rf'What quantity of (.+?) is on hand at close if the {pat} is selected\?',
    )
    ms=[m for f in frames if (m:=re.fullmatch(f,query,re.I))]
    assert len(ms)==1
    return alias,ms[0][1]


def _indirect(unit,basis,rank,style,early):
    assert rank in (0,1)
    word=ORDINALS[style%len(ORDINALS)][rank]
    suffix='opening instruction' if early else 'instruction after the common change'
    if basis=='alternative_list':
        noun=(f'the route named {word} in the list of alternatives' if style%3!=2
              else f'the route mentioned {word} in the sentence listing the alternatives')
    else:
        noun=(f'the route whose {suffix} is written {word} in the notes')
    if style%2:
        return f'How many {unit} would the closing record show for {noun}?'
    return f'If they select {noun}, what is the ending count of {unit}?'


def _verify(row,body,question):
    digits=[(m.span(),int(m.group())) for m in DIGIT.finditer(row['text'])]
    new=[(m.span(),int(m.group())) for m in DIGIT.finditer(body+' '+question)]
    assert digits==new and len(new) in (4,5)
    assert not DIGIT.search(question)
    nums=[v for _,v in new]
    i,a,j,b,k=row['plan']
    assert len({i,j,k})==3 and all(0<=p<len(nums) for p in (i,j,k))
    mid=OP[a](nums[i],nums[j])
    result=OP[b](mid,nums[k])
    assert 0<=mid<=127 and 0<=result<=127
    assert mid==row['provenance']['intermediate'] and result==row['answer']


def _rows(seed,parents,split):
    source=(original.training_rows if split=='train' else original.development_rows)(seed,parents)
    out=[];seen=set()
    for k,(a,b) in enumerate(zip(source[::2],source[1::2],strict=True)):
        assert a['parent']==b['parent'] and a['body']==b['body']
        assert a['plan']!=b['plan'] and a['answer']!=b['answer']
        base_body=a['body']
        early=a['family'].endswith('early_branch')
        assert a['family']==b['family']
        header,directive=_resolve_body(base_body,early)
        basis=SOURCES[k%2]; order=header if basis=='alternative_list' else directive
        parent=f'goal-coref-v54-{split}-{seed}-{k:04d}'
        receipt=[]
        for r in (a,b):
            alias,unit=_literal_goal(r['question'],header)
            rank=order.index(alias)
            question=_indirect(unit,basis,rank,k//2,early)
            assert all(not _name(x).search(question) for x in header)
            assert r['text']==base_body+' '+r['question']
            _verify(r,base_body,question)
            receipt.append((r,alias,rank,question))
        assert receipt[0][1]!=receipt[1][1] and {x[2] for x in receipt}=={0,1}
        assert receipt[0][3]!=receipt[1][3]
        for view in (0,1):
            for goal,(r,alias,rank,indirect) in enumerate(receipt):
                query=r['question'] if view==0 else indirect
                text=base_body+' '+query
                assert text not in seen
                seen.add(text)
                out.append(dict(r,id=f'{parent}-{view}-{goal}',parent=parent,text=text,question=query,
                                view=view,goal=goal,question_view='literal' if view==0 else 'indirect',
                                reference_basis=basis,referent_order=rank,
                                provenance=dict(r['provenance'],v51_source_id=r['id'],checked_referent=alias,
                                                synthetic_query_only=(view==1))))
    assert len(out)==len(seen)==4*parents
    return out


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=36):
    return _rows(seed,parents,'dev')


def audit(seed,parents=216):
    rows=training_rows(seed,parents)
    each={v:[r for r in rows if r['view']==v] for v in (0,1)}
    digest=lambda a:sha256(json.dumps(a,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    matching=Counter((x['reference_basis'],x['referent_order']) for x in each[1])
    return {'rows':len(rows),'parents':parents,'rows_per_view':{v:len(rs) for v,rs in each.items()},
            'indirect_basis_rank':{f'{basis}/{order}':n for (basis,order),n in matching.items()},
            'texts_sha256_by_view':{v:digest(sorted(r['text'] for r in rs)) for v,rs in each.items()},
            'labels_sha256':digest([(r['parent'],r['goal'],r['plan'],r['answer']) for r in each[0]]),
            'scope':'Synthetic queries only. Exact source body, arithmetic, operands and target goals retained. '
                    'Explicit ordinal referencing, not general pronoun or cross-document coreference.'}
