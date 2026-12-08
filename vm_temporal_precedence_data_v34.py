"""Balanced report-order augmentation of original V33 train/dev pairs.

Four typed events = opening snapshot + three chronologically sequenced
adjustments. Numeric distractors are visible but have no precedence edges.
Only raw text is a model feature; all layout/edge metadata is supervision.
"""
from collections import Counter
from itertools import combinations, permutations
from operator import add, mul, sub
import re

import vm_mixed_depth_anchor_data_v33 as base

DIGIT=re.compile(r'[0-9]+')
OP={'+':add,'-':sub,'*':mul}
LAYOUT=tuple(permutations(range(4)))
CUES={
    'train': (
        ('At the morning check,','At the midday check,','At the evening check,'),
        ('Morning check entry:','Midday check entry:','Evening check entry:'),
        ('The morning check records that','The midday check records that','The evening check records that'),
        ('During the morning check,','During the midday check,','During the evening check,'),
    ),
    'dev': (
        ('At sunrise,','At lunchtime,','At sunset,'),
        ('Sunrise log:','Lunchtime log:','Sunset log:'),
        ('The sunrise entry says that','The lunchtime entry says that','The sunset entry says that'),
        ('When sunrise came,','As lunch began,','When sunset came,'),
    ),
}
HEAD={
    'train': ('The annotated receipts were copied into the ledger as found. ',
              'Here are the notes from the record. '),
    'dev': ('The notebook quotes the relevant entries below. ',
            'The transcribed notes follow. '),
}


def _parse(narrative,split):
    sentences=re.split(r'(?<=\.) ',narrative)
    assert len(sentences) in (4,5)
    # V30/V33 opening was invariably the first prose sentence and digit.
    opening=sentences.pop(0)
    assert len(DIGIT.findall(opening))==1
    adjustments={}
    unrelated=None
    for sentence in sentences:
        matches=[(j,tag) for j,tag in enumerate(base.CHRONO[split]) if sentence.startswith(tag)]
        if matches:
            assert len(matches)==1
            j,tag=matches[0]
            assert j not in adjustments and len(DIGIT.findall(sentence))==1
            adjustments[j]=sentence[len(tag):].lstrip()
        else:
            assert unrelated is None and len(DIGIT.findall(sentence))==1
            unrelated=sentence
    assert set(adjustments)=={0,1,2}
    return opening,adjustments,unrelated


def _decorate(value,tag):
    assert value and value.endswith('.')
    return f'{tag} {value}'


def _replay(numbers,plan):
    result=numbers[plan[0]]
    used=plan[::2]
    assert len(set(used))==len(used) and all(0<=i<len(numbers) for i in used)
    for o,i in zip(plan[1::2],plan[2::2],strict=True):
        result=OP[o](result,numbers[i])
        assert 0<=result<=127
    return result


def _rows(seed,parents,split):
    loader=base.training_rows if split=='train' else base.development_rows
    original=loader(seed,parents)
    rows=[]; all_text=set()
    for index,(short,long) in enumerate(zip(original[::2],original[1::2],strict=True)):
        opening_short,_,query_short=short['text'].rpartition('. ')
        opening_long,_,query_long=long['text'].rpartition('. ')
        assert opening_short==opening_long and short['parent']==long['parent']
        old_body=opening_short+'.'
        opening,adjustments,distractor=_parse(old_body,split)
        phase=(index//24+index%24)%4
        scheduled=[opening,*(_decorate(adjustments[j],tag) for j,tag in enumerate(CUES[split][phase]))]
        layout=LAYOUT[index%24]
        chunks=[(j,scheduled[j]) for j in layout]
        if distractor is not None:
            chunks.insert((index//24+2*index)%5,(None,distractor))
        char_spans={}
        paragraphs=[HEAD[split][(index//12)%2].strip()]
        for chron,sentence in chunks:
            matches=list(DIGIT.finditer(sentence))
            assert len(matches)==1
            start=sum(map(len,paragraphs))+len(paragraphs)
            char_spans[chron]=start+matches[0].start()
            paragraphs.append(sentence)
        narrative=' '.join(paragraphs)
        digits=list(DIGIT.finditer(narrative))
        assert len(digits)==4+int(distractor is not None)
        ordinal_by_start={m.start():i for i,m in enumerate(digits)}
        event_order=[ordinal_by_start[char_spans[j]] for j in range(4)]
        new_distractor=ordinal_by_start[char_spans[None]] if distractor is not None else None
        assert len(set(event_order))==4 and new_distractor not in event_order
        # Independent parsed digit values certify no changed operands or effects.
        old_nums=list(map(int,DIGIT.findall(old_body)))
        new_nums=[int(m.group()) for m in digits]
        assert Counter(old_nums)==Counter(new_nums)
        assert [old_nums[i] for i in long['plan'][::2]]==[new_nums[i] for i in event_order]
        chronological_rank={ordinal:j for j,ordinal in enumerate(event_order)}
        edges=[[i,j,int(chronological_rank[i]<chronological_rank[j])]
               for i,j in combinations(sorted(event_order),2)]
        assert len(edges)==6 and all(i<j and new_distractor not in (i,j) for i,j,_ in edges)
        new_parent=f'temporal-v34-{split}-{seed}-{index:04d}'
        for source,query in ((short,query_short),(long,query_long)):
            text=narrative+' '+query
            assert [(m.span(),m.group()) for m in DIGIT.finditer(text)]==[(m.span(),m.group()) for m in digits]
            depth=source['depth']; ops=source['plan'][1::2]
            plan=[event_order[0]]
            for op,ordinal in zip(ops,event_order[1:depth+1],strict=True):
                plan.extend((op,ordinal))
            assert _replay(new_nums,plan)==source['answer']
            assert event_order[depth]==plan[-1]
            assert text not in all_text
            all_text.add(text)
            rows.append(dict(source,id=f'{new_parent}-{depth}',parent=new_parent,text=text,
                             plan=plan,anchor_index=event_order[depth],event_order=event_order.copy(),
                             precedence_pairs=[edge.copy() for edge in edges],
                             provenance=dict(source['provenance'],v33_source_id=source['id'],
                                             printed_event_order=[j-1 for j in layout if j],
                                             augmented_report_layout=list(layout),cue_style=phase,
                                             distractor_pointer=new_distractor)))
    assert len(rows)==len(original)==2*parents
    return rows


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')
