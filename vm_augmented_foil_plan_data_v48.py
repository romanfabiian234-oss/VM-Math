"""Matched V46 TRAIN originals and explicit SYNTHETIC-foil hybrid variants."""
from collections import Counter
from hashlib import sha256
import json
from operator import add, mul, sub
from random import Random
import re

import vm_authentic_continuation_op_data_v46 as base
from vm_authentic_pair_op_data_v41 import _boundaries, _physical

SOURCE_PATH=base.SOURCE_PATH
OP={'+':add,'-':sub,'*':mul}
UNIT = re.compile(
    r'\s+(dollars|cents|tickets|apples|eggs|books|coins|cookies|pencils|cards|balls|boxes|'
    r'stickers|bananas|people|miles|hours|minutes|days|points|pieces|flowers|cups|pens|'
    r'shirts|bottles|bags|students)\b',re.I)
SITES=('Pebble Annex','Oriel Branch','North Reed Depot','Clover Archive','Violet Shed','Juniper Quay')
FAMILIES=('shipment','location','admin','code','same_unit','same_unit')
GSM_TEXT_SHA='78cb46036d25f46537e0bf817d12b87af6aa16ae36aa7017254ac3aed6aa9b8c'


def _canon(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def _extra(style,n,site,unit):
    if style=='shipment':
        return f'A separate shipment bound only for {site} contained {n} blank envelopes.',style
    if style=='location':
        return f'In the unrelated archive at {site}, a survey listed {n} empty shelves.',style
    if style=='admin':
        return f'The maintenance register for {site}, which concerns a different job, lists {n} inspection forms.',style
    if style=='code':
        return f'An unrelated key cabinet at {site} is marked with the access label {n}.',style
    if unit:
        return f'The old record from {site} lists {n} {unit} for a separate job.', 'same_unit'
    return f'An archived list for an unrelated event at {site} records {n} wall signs.','archive_fallback'


def _question_and_cuts(text):
    borders=_boundaries(text)
    q0=borders[-1] if borders else 0
    # Be conservative about unclear sentence boundaries or multiple questions.
    if not text.rstrip().endswith('?') or text.count('?')!=1:
        return text,()
    before=[cut for cut in borders if 0<cut<q0]
    return text[q0:],tuple(before)


def _replay(vals,plan):
    i,p,j,q,k=plan
    assert len({i,j,k})==3 and all(0<=x<len(vals) for x in (i,j,k))
    a=OP[p](vals[i],vals[j]); b=OP[q](a,vals[k])
    assert 0<=a<=127 and 0<=b<=127
    return a,b


def paired_rows(seed=37,source=SOURCE_PATH):
    """Return 109 (exact raw row, newly augmented hybrid row) ephemeral pairs."""
    original=base.training_rows(source=source)
    assert len(original)==109 and sha256(_canon(sorted(r['text'] for r in original))).hexdigest()==GSM_TEXT_SHA
    rng=Random(f'vm-hybrid-extra-digit/v48/{seed}')
    result=[]
    for k,r in enumerate(original):
        text=r['text']; nums=_physical(text)
        assert len(nums)==3
        raw_values=[v for _,_,_,v in nums]
        used=set(raw_values)|{r['verified_intermediate'],r['answer']}
        foil_value=rng.choice([x for x in range(2,128) if x not in used])
        site=rng.choice([s for s in SITES if s.casefold() not in text.casefold()])
        candidates=[m[1].lower() for _,_,stop,_ in nums if (m:=UNIT.match(text[stop:]))]
        style=FAMILIES[(k+seed)%len(FAMILIES)]
        extra,style=_extra(style,foil_value,site,rng.choice(candidates) if candidates else None)
        assert len(_physical(extra))==1 and _physical(extra)[0][3]==foil_value and extra.endswith('.')
        question,cuts=_question_and_cuts(text)
        # Mix prefix and genuine inter-fact placement, without touching the question.
        at=rng.choice(cuts) if cuts and k%3!=0 else 0
        inserted=extra+' '
        hybrid_text=text[:at]+inserted+text[at:]
        assert hybrid_text[:at]+hybrid_text[at+len(inserted):]==text
        assert hybrid_text.endswith(question)
        hybrid_nums=_physical(hybrid_text)
        assert len(hybrid_nums)==4
        idx_by_char={l:(i,v) for i,(_,l,_,v) in enumerate(hybrid_nums)}
        relocate={}
        for ordinal,(_,left,_,v) in enumerate(nums):
            shifted=left+len(inserted) if left>=at else left
            new,new_v=idx_by_char[shifted]
            assert new_v==v
            relocate[ordinal]=new
        foil=[idx for idx,(_,left,_,v) in enumerate(hybrid_nums) if at<=left<at+len(inserted)]
        assert len(foil)==1 and foil[0] not in relocate.values() and hybrid_nums[foil[0]][3]==foil_value
        a,p,b,q,c=r['plan']
        hybrid_plan=[relocate[a],p,relocate[b],q,relocate[c]]
        assert foil[0] not in hybrid_plan[::2]
        verify=(r['verified_intermediate'],r['answer'])
        assert _replay(raw_values,r['plan'])==_replay([v for _,_,_,v in hybrid_nums],hybrid_plan)==verify
        parent=f"v48-{r['id']}"
        shared={'parent':parent,'source_id':r['id'],'answer':r['answer'],'verified_intermediate':r['verified_intermediate'],
                'status':'unique','source_split':'train'}
        raw=dict(shared,id=parent+'-raw',condition='raw',text=text,plan=r['plan'].copy(),
                 foil_index=None,augmentation='none',
                 numeric_token_indices=[i for i,_,_,_ in nums],numeric_char_spans=[[l,h] for _,l,h,_ in nums])
        hybrid=dict(shared,id=parent+'-hybrid',condition='hybrid',text=hybrid_text,plan=hybrid_plan,
                    foil_index=foil[0],augmentation='synthetic_independent_sentence',
                    numeric_token_indices=[i for i,_,_,_ in hybrid_nums],
                    numeric_char_spans=[[l,h] for _,l,h,_ in hybrid_nums],
                    foil_family=style,placement='between_facts' if at else 'before_narrative',
                    insertion_span=[at,at+len(inserted)])
        result.append((raw,hybrid))
    assert len({r['source_id'] for r,_ in result})==len(result)
    assert len({h['text'] for _,h in result})==len(result)
    return result


def training_rows(seed=37,source=SOURCE_PATH):
    return [row for pair in paired_rows(seed,source) for row in pair]


matched_rows=training_rows


def rows_for_arm(arm,seed=37,source=SOURCE_PATH):
    if arm not in ('raw','hybrid'):
        raise ValueError('expected raw or hybrid')
    return [pair[arm=='hybrid'] for pair in paired_rows(seed,source)]


def audit_source(seed=37,source=SOURCE_PATH):
    pairs=paired_rows(seed,source)
    aa,bb=zip(*pairs,strict=True)
    count=lambda rows:dict(Counter(''.join(r['plan'][1::2]) for r in rows))
    assert count(aa)==count(bb)
    return {'seed':seed,'parents':len(pairs),'rows':2*len(pairs),'source_split':'TRAIN',
            'source_sha256':base.SOURCE_SHA256,'source_commit':base.SOURCE_COMMIT,
            'ordered_operation_pairs_each_arm':count(aa),
            'foil_family':dict(Counter(r['foil_family'] for r in bb)),
            'foil_positions':dict(Counter(r['foil_index'] for r in bb)),
            'insertion_position':dict(Counter(r['placement'] for r in bb)),
            'raw_text_sha256':sha256(_canon(sorted(r['text'] for r in aa))).hexdigest(),
            'hybrid_text_sha256':sha256(_canon(sorted(r['text'] for r in bb))).hexdigest(),
            'hybrid_pointer_target_sha256':sha256(_canon([(r['source_id'],r['plan'],r['foil_index']) for r in bb])).hexdigest(),
            'scope':'Original V46 stories; hybrid branch appends one original synthetic independent sentence, '
                    'not authentic foil data. No held comparisons, model training or raw publication.'}
