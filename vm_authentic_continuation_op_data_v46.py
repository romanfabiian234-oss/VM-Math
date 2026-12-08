"""Direct real second-step supervision from the pinned strict GSM8K TRAIN receipts.

No independent evaluation fixture is opened here. Rows are ephemeral and
must not be written to public artifacts. Intermediate values are offline
verification artifacts, not raw inference features.
"""
from collections import Counter
from hashlib import sha256
import json
from operator import add, mul, sub

import vm_authentic_pair_op_data_v41 as aux
import vm_continuation_transfer_data_v45 as prior

SOURCE_PATH=prior.SOURCE_PATH
SOURCE_SHA256=prior.source.SOURCE_SHA256
SOURCE_COMMIT=prior.source.SOURCE_COMMIT
V45_RECEIPT_SHA256='352f94ab66fc0c2d0c162b1da3265cba640091961b0781c35b66ae1626942f63'
V41_TARGET_SHA256='92376d38d0917341daf5203632b55584227ace79190d8b2e7e7dd2108774b8e3'
OP={'+':add,'-':sub,'*':mul}


def _canon(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def _prepare(source):
    receipts=prior.training_receipts(source_path=source,limit=127)
    prior_sha=sha256(_canon([(r['id'],r['plan'],r['first_calculation'],r['continuation']) for r in receipts])).hexdigest()
    if prior_sha!=V45_RECEIPT_SHA256:
        raise ValueError('strict V45 receipts changed')
    first_aux=aux.training_rows(source=source,limit=127)
    first_aux_sha=sha256(_canon([(r['id'],r['first_plan_targets']) for r in first_aux])).hexdigest()
    if first_aux_sha!=V41_TARGET_SHA256:
        raise ValueError('V41 auxiliary source changed')
    aux_ids={r['id'] for r in first_aux}
    aux_text={r['text'] for r in first_aux}
    ids={r['id'] for r in receipts}
    texts={r['text'] for r in receipts}
    id_hits, text_hits=ids&aux_ids,texts&aux_text
    out=[]
    for r in receipts:
        if r['id'] in id_hits or r['text'] in text_hits:
            continue
        i,a,j,b,k=r['plan']
        assert len({i,j,k})==3 and (a,b)==(r['first_calculation']['operator'],r['continuation']['operator'])
        assert [i,j]==r['first_calculation']['physical_pair'] and k==r['continuation']['physical_pointer']
        ival=r['first_calculation']['result']
        assert type(ival) is int and 0<=ival<=127
        visible=[int(r['text'][lo:hi]) for lo,hi in r['numeric_char_spans']]
        assert len(set(visible))==len(visible)==3
        assert OP[a](visible[i],visible[j])==ival
        assert OP[b](ival,visible[k])==r['continuation']['verified_result']==r['answer']
        validity=all(0<=z<=127 for z in (*visible,ival,r['answer']))
        assert validity
        out.append(dict(r,first_pair=[i,j],first_op=a,second_pointer=k,second_op=b,
                        verified_intermediate=ival,intermediate_use_count=1))
    assert len({r['id'] for r in out})==len({r['text'] for r in out})==len(out)
    assert not ({r['id'] for r in out}&aux_ids or {r['text'] for r in out}&aux_text)
    return out,{'v45_receipts':len(receipts),'v41_first_aux':len(first_aux),
                'id_overlap_before_filter':len(id_hits),'exact_text_overlap_before_filter':len(text_hits),
                'v45_receipt_sha256':prior_sha,'v41_target_sha256':first_aux_sha}


def training_rows(source=SOURCE_PATH):
    """Return strict real Train-only continuation examples with explicit pointers."""
    return _prepare(source)[0]


def audit_source(source=SOURCE_PATH):
    rows,m=_prepare(source)
    return dict(m,rows=len(rows),split='train',source_sha256=SOURCE_SHA256,source_commit=SOURCE_COMMIT,
                source=prior.source.SOURCE_URL,license=prior.source.LICENSE_URL,
                first_operations=dict(Counter(r['first_op'] for r in rows)),
                second_operations=dict(Counter(r['second_op'] for r in rows)),
                second_pointer_ordinals=dict(Counter(r['second_pointer'] for r in rows)),
                accepted_text_sha256=sha256(_canon(sorted(r['text'] for r in rows))).hexdigest(),
                target_sha256=sha256(_canon([(r['id'],r['first_pair'],r['first_op'],r['second_pointer'],
                                             r['second_op'],r['verified_intermediate']) for r in rows])).hexdigest(),
                prospective_held_comparison='not inspected or compared; TRAIN-only provenance is verified, '
                                            'no exact-text disjointness claim against an unopened panel',
                scope='local in-memory original author annotations only; no fit, raw archival/publication or TEST')
