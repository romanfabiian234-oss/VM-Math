"""Paired text-only stopping targets derived from original V26 TRAIN/dev stories."""
from collections import Counter, defaultdict
from operator import add, mul, sub
import re

import vm_three_step_story_synthetic as source

OP={'+':add,'-':sub,'*':mul}
DIGITS=re.compile(r'[0-9]+')
QUESTIONS={
    'train': (
        ('What amount was recorded once the midday check was done?',
         'What amount was recorded once the evening check was done?'),
        ('How much did the tally show right after the midday entry?',
         'How much did the tally show right after the evening entry?'),
        ('What was the count through the midday check, without any later entries?',
         'What was the count through the evening check, without any later entries?'),
        ('After the midday entry took effect, what balance stood on the record?',
         'After the evening entry took effect, what balance stood on the record?'),
    ),
    'dev': (
        ('What total stood in the record at the close of the lunchtime adjustment?',
         'What total stood in the record at the close of the sunset adjustment?'),
        ('Give the count just once the lunchtime entry had been posted.',
         'Give the count just once the sunset entry had been posted.'),
        ('What amount was on hand as the lunchtime change was completed?',
         'What amount was on hand as the sunset change was completed?'),
        ('What was the quantity immediately after the entry at lunchtime?',
         'What was the quantity immediately after the entry at sunset?'),
    ),
}


def _replay(text,plan):
    nums=[int(m.group()) for m in DIGITS.finditer(text)]
    assert len(nums) in (4,5) and len(set(nums))==len(nums)
    assert len(plan) in (5,7) and len(set(plan[::2]))==len(plan[::2])
    assert all(0<=i<len(nums) for i in plan[::2])
    result=nums[plan[0]]
    for op,i in zip(plan[1::2],plan[2::2],strict=True):
        result=OP[op](result,nums[i])
        assert 0<=result<=127
    return result


def _rows(seed,parents,split):
    if type(parents) is not int or not 27<=parents<=270 or parents%27:
        raise ValueError('parents must be divisible by 27 and within 27..270')
    pick=source.training_rows if split=='train' else source.development_rows
    needed=parents//27
    counts=defaultdict(int)
    selected=[]
    seen=set()
    for extra in range(8):
        base=pick(seed if extra==0 else seed+91_009*extra,parents)
        # First variant of each V26 parent preserves equal representation of
        # the original 27 triples. Skip equal prefix/full endpoints, and fill
        # only its matching stratum from the next deterministic cohort.
        for row in base[::2]:
            triple=tuple(row['plan'][1::2])
            if counts[triple]>=needed:
                continue
            text=row['text']
            body,separator,_=text.rpartition('. ')
            assert separator and len(row['plan'])==7
            narrative=body+'.'
            if narrative in seen:
                continue
            earlier=_replay(narrative,row['plan'][:5])
            later=_replay(narrative,row['plan'])
            assert earlier==row['provenance']['formal_intermediates'][1]
            assert later==row['answer']
            if earlier==later:
                continue
            seen.add(narrative);counts[triple]+=1
            selected.append((narrative,row,earlier,later))
        if len(selected)==parents:
            break
    else:
        raise RuntimeError('not enough distinct-outcome stories across all 27 triplets')
    assert counts=={o:needed for o in source.TRIPLES}
    result=[]
    for j,(narrative,row,earlier,later) in enumerate(selected):
        parent=f'mixed-depth-{split}-{seed}-{j:04d}'
        cutoffs=QUESTIONS[split][j%len(QUESTIONS[split])]
        physical=[(m.start(),m.end(),m.group()) for m in DIGITS.finditer(narrative)]
        for depth,question,answer in zip((2,3),cutoffs,(earlier,later),strict=True):
            assert not DIGITS.search(question)
            text=narrative+' '+question
            assert physical==[(m.start(),m.end(),m.group()) for m in DIGITS.finditer(text)]
            plan=row['plan'][:2*depth+1]
            assert _replay(text,plan)==answer
            result.append(dict(id=f'{parent}-{depth}',parent=parent,depth=depth,
                               family=row['family'],text=text,plan=plan,answer=answer,status='unique',
                               provenance={'source':'original_synthetic_v26_train_view',
                                           'source_id':row['id'],'source_split':split,
                                           'printed_event_order':row['provenance']['printed_event_order'],
                                           'distractor_pointer':row['provenance']['distractor_pointer']}))
    assert len(result)==len({r['text'] for r in result})==2*parents
    return result


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')
