"""Explicit event-op supervision over unchanged V35 TRAIN/development rows."""
from collections import Counter
from operator import add, mul, sub
import re

import vm_temporal_equivariance_data_v35 as views
import vm_mixed_depth_anchor_data_v33 as originals

DIGIT=re.compile(r'[0-9]+')
SENTENCE=re.compile(r'(?<=\.) ')
OP={'+':add,'-':sub,'*':mul}
# Independent lexical validation of the authored adjustment clauses only.
# These rules check receipts offline, never supply inference features.
CUE={
    '+':re.compile(r'\b(?:awarded|granted a bonus|lifted the current tally|put .* additional|deposit supplied|posted a refund|slipped in|dropped|delivery brought in)\b',re.I),
    '-':re.compile(r'\b(?:docked|assessed a penalty|lowered the current tally|canceled|charge took|posted a fee|took .* out|visitor collected)\b',re.I),
    '*':re.compile(r'\b(?:was revalued|the value of|fold score boost|traded each|promotion replaced|times its value|exchange traded away|replaced each token|was traded in)\b',re.I),
}


def _clauses(text):
    body,sep,question=text.rpartition('. ')
    assert sep and not DIGIT.search(question)
    blocks=[s for s in SENTENCE.split(body+'.') if DIGIT.search(s)]
    assert all(len(DIGIT.findall(s))==1 for s in blocks)
    numbers=[int(DIGIT.search(s).group()) for s in blocks]
    assert numbers==list(map(int,DIGIT.findall(text)))
    return blocks,numbers


def _rows(seed,parents,split):
    base_fn=originals.training_rows if split=='train' else originals.development_rows
    orig={r['id']:r for r in base_fn(seed,parents)}
    view_fn=views.training_rows if split=='train' else views.development_rows
    cohort=view_fn(seed,parents)
    result=[]
    for group in zip(cohort[::4],cohort[1::4],cohort[2::4],cohort[3::4],strict=True):
        assert len({r['parent'] for r in group})==1
        assert [(r['view'],r['depth']) for r in group]==[(0,2),(0,3),(1,2),(1,3)]
        previous_labels=None
        for short,long in (group[:2],group[2:]):
            assert short['event_order']==long['event_order'] and short['plan']==long['plan'][:5]
            old_id=long['provenance']['source_id']
            # V35 keeps the V30 original source ID as provenance; its own
            # depth3 ancestor is recoverable via V34 receipt and parent-key suffix.
            receipt_id=long['provenance']['v34_source_id']
            idx=int(receipt_id.split('-')[-2])
            orig_id=f'mixed-depth-{split}-{seed}-{idx:04d}-3'
            reference=orig[orig_id]
            assert reference['provenance']['source_id']==old_id
            assert reference['answer']==long['answer']
            raw,numbers=_clauses(long['text'])
            short_raw,short_numbers=_clauses(short['text'])
            assert raw==short_raw and numbers==short_numbers
            assert len(set(numbers))==len(numbers) in (4,5)
            event_order=long['event_order']
            assert event_order==long['plan'][::2] and len(event_order)==4
            original_numbers=list(map(int,DIGIT.findall(reference['text'])))
            assert [numbers[i] for i in event_order]==[original_numbers[i] for i in reference['plan'][::2]]
            map_=[None]*len(numbers)
            value=numbers[event_order[0]]; sorted_semantics=[]
            for k,physical in enumerate(event_order[1:]):
                semantic=[label for label,pattern in CUE.items() if pattern.search(raw[physical])]
                expected=reference['plan'][1+2*k]
                assert semantic==[expected]==[long['plan'][1+2*k]], (semantic,expected,raw[physical])
                map_[physical]=expected
                sorted_semantics.append((numbers[physical],expected))
                value=OP[expected](value,numbers[physical])
                assert 0<=value<=127
                if k==1:
                    assert value==short['answer']
            assert value==long['answer']
            if previous_labels is None:
                previous_labels=sorted_semantics
            else:
                assert previous_labels==sorted_semantics
            assert map_[event_order[0]] is None and sum(v is not None for v in map_)==3
            foil=long['provenance']['distractor_pointer']
            if foil is not None:
                assert map_[foil] is None and foil not in event_order
            assert map_[event_order[-1]]==reference['plan'][-2]  # future step for shorter query
            result.extend(dict(r,event_operators=map_.copy()) for r in (short,long))
    assert len(result)==len(cohort)==4*parents
    return result


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')
