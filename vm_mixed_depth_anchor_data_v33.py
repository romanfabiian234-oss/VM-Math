"""Training-only V33 view of original V30 pairs with last-event pointer labels."""
from operator import add, mul, sub
import re

import vm_mixed_depth_story_data as source
from vm_three_step_story_synthetic import DIGITS

OP={'+':add,'-':sub,'*':mul}
CHRONO={
    'train': ('At the morning check,','At the midday check,','At the evening check,'),
    'dev': ('At sunrise,','At lunchtime,','At sunset,'),
}


def _independent_event_pointers(narrative,split):
    hits=list(DIGITS.finditer(narrative))
    pointers={m.start():i for i,m in enumerate(hits)}
    event=[]
    for phase in CHRONO[split]:
        assert narrative.count(phase)==1
        start=narrative.index(phase)
        end=narrative.index('.',start)
        candidates=list(DIGITS.finditer(narrative,start,end))
        assert len(candidates)==1
        event.append((start,pointers[candidates[0].start()]))
    printed=sorted(range(3),key=lambda i:event[i][0])
    ordinals=[ix for _,ix in event]
    assert len(set(ordinals))==3
    return hits,ordinals,printed


def _rows(seed,parents,split):
    loader=source.training_rows if split=='train' else source.development_rows
    src=loader(seed,parents)
    rows=[]
    for short,long in zip(src[::2],src[1::2],strict=True):
        prefix,sep,ask=short['text'].rpartition('. ')
        body,longsep,longask=long['text'].rpartition('. ')
        assert short['parent']==long['parent'] and (short['depth'],long['depth'])==(2,3)
        assert prefix==body and sep==longsep=='. ' and ask!=longask
        assert not DIGITS.search(ask) and not DIGITS.search(longask)
        hits,ordinals,printed=_independent_event_pointers(body+'.',split)
        assert printed==short['provenance']['printed_event_order']==long['provenance']['printed_event_order']
        assert short['plan']==long['plan'][:5] and short['answer']!=long['answer']
        for row in (short,long):
            depth=row['depth']
            got=list(DIGITS.finditer(row['text']))
            assert [(x.span(),x.group()) for x in got]==[(x.span(),x.group()) for x in hits]
            plan=row['plan']
            assert len(plan)==2*depth+1
            assert plan[2::2]==ordinals[:depth]
            assert plan[0] not in ordinals
            distractor=row['provenance']['distractor_pointer']
            if distractor is not None:
                assert distractor not in plan[::2] and distractor not in ordinals
            nums=[int(x.group()) for x in got]
            value=nums[plan[0]]
            for op,i in zip(plan[1::2],plan[2::2],strict=True):
                value=OP[op](value,nums[i])
                assert 0<=value<=127
            assert value==row['answer']
            anchor=ordinals[depth-1]
            assert anchor==plan[-1]
            rows.append(dict(row,anchor_index=anchor))
        assert rows[-2]['anchor_index']!=rows[-1]['anchor_index']
    assert len(rows)==len(src)==2*parents
    return rows


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')
