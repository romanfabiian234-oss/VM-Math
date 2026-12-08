"""Original, balanced three-step story curriculum. Not GSM8K or a held source."""
from collections import Counter
from itertools import product, permutations
from operator import add, mul, sub
from random import Random
import re

OPS=('+','-','*')
TRIPLES=tuple(product(OPS,repeat=3))
APPLY={'+':add,'-':sub,'*':mul}
PRINTER_ORDERS=tuple(permutations(range(3)))
PLACES={
    'train': (
        ('game','the festival scoreboard','points','the scorekeeper'),
        ('game','the tabletop final','points','the referee'),
        ('game','the orchard quiz board','points','the judge'),
        ('credit','the arcade ledger','credits','the clerk'),
        ('credit','the club reward account','credits','the manager'),
        ('token','the craft fair counter','tokens','the volunteer'),
        ('token','the prize counter','tokens','the attendant'),
        ('token','the puzzle booth','tokens','the booth keeper'),
    ),
    'dev': (
        ('game','the library tournament tracker','marks','the umpire'),
        ('credit','the cinema voucher account','vouchers','the bookkeeper'),
        ('token','the market redemption pouch','coupons','the cashier'),
    ),
}
DIGITS=re.compile(r'[0-9]+')


def _state(values,ops):
    result=[values[0]]
    for op,a in zip(ops,values[1:],strict=True):
        result.append(APPLY[op](result[-1],a))
    return result


def _cue(kind,unit,subject,op,v,dev,style):
    if kind=='game':
        if dev:
            table={'+':f'{subject} awarded {v} {unit}.',
                   '-':f'{subject} docked {v} {unit}.',
                   '*':f'Every existing mark was revalued as {v} marks, replacing the previous tally.'}
        elif style%2:
            table={'+':f'{subject} granted a bonus of {v} {unit}.',
                   '-':f'{subject} assessed a penalty of {v} {unit}.',
                   '*':f'A bonus rule gave each {unit[:-1]} then on the board the value of {v} {unit}.'}
        else:
            table={'+':f'{subject} lifted the current tally by {v} {unit}.',
                   '-':f'{subject} lowered the current tally by {v} {unit}.',
                   '*':f'A {v}-fold score boost recalculated the tally as it stood then.'}
    elif kind=='credit':
        if dev:
            table={'+':f'{subject} put {v} additional {unit} into the account.',
                   '-':f'{subject} canceled {v} of the {unit} currently in the account.',
                   '*':f'The account traded each voucher then on hand for {v} vouchers.'}
        elif style%2:
            table={'+':f'A deposit supplied {v} {unit} to the account.',
                   '-':f'A charge took {v} {unit} out of the account.',
                   '*':f'For every credit already in the account, the promotion replaced it with {v} {unit}.'}
        else:
            table={'+':f'{subject} posted a refund of {v} {unit}.',
                   '-':f'{subject} posted a fee of {v} {unit}.',
                   '*':f'A promotion increased the current balance to {v} times its value immediately before the promotion.'}
    else:
        if dev:
            table={'+':f'{subject} slipped in {v} more {unit}.',
                   '-':f'{subject} took {v} {unit} out of the pouch.',
                   '*':f'An exchange traded away every coupon then in the pouch for {v} new coupons each.'}
        elif style%2:
            table={'+':f'{subject} dropped {v} new {unit} into the container.',
                   '-':f'{subject} took {v} {unit} out of the container.',
                   '*':f'The exchange booth replaced each token currently in stock with {v} new {unit}.'}
        else:
            table={'+':f'A delivery brought in {v} {unit}.',
                   '-':f'A visitor collected {v} {unit} from the existing stock.',
                   '*':f'Every token currently in stock was traded in for {v} replacement {unit}.'}
    return table[op]


def _render(values,ops,context,style,show,distractor,dev):
    kind,place,unit,subject=context
    if dev:
        opening=f'Before any change, the tally at {place} was {values[0]} {unit}.'
        phases=('At sunrise, ','At lunchtime, ','At sunset, ')
        query=f'What was the quantity of {unit} after sunset?'
        note=None if distractor is None else f'A separate display that never entered the tally showed {distractor} {unit}.'
    else:
        opening=(f'{place.capitalize()} began with {values[0]} {unit} before the adjustments.' if style%2
                 else f'Before the day’s changes, the opening amount at {place} was {values[0]} {unit}.')
        phases=('At the morning check, ','At the midday check, ','At the evening check, ')
        query=f'How many {unit} were recorded after the evening check?'
        note=None if distractor is None else f'The separate practice tally had {distractor} {unit} and never affected this tally.'
    phrases=[]
    for j in show:
        phrase=_cue(kind,unit,subject,ops[j],values[j+1],dev,style)
        phrases.append(phases[j]+phrase[0].lower()+phrase[1:])
    clauses=[opening,*phrases]
    if note is not None:
        clauses.insert(1+style%4,note)
    text=' '.join(clauses+[query])
    raw=list(map(int,DIGITS.findall(text)))
    assert len(raw)==4+int(note is not None) and len(set(raw))==len(raw)
    assert set(raw)==set(values)|({distractor} if note is not None else set())
    i,j,k,l=(raw.index(x) for x in values)
    plan=[i,ops[0],j,ops[1],k,ops[2],l]
    # Independently evaluate the rendered lexical pointers, not the chosen slots.
    result=raw[i]
    for op,ptr in zip(plan[1::2],plan[2::2],strict=True):
        if op=='+': result+=raw[ptr]
        elif op=='-': result-=raw[ptr]
        else: result*=raw[ptr]
        assert 0<=result<=127
    trajectory=_state(values,ops)
    assert result==trajectory[-1]
    return dict(text=text,plan=plan,answer=result,status='unique',
                provenance={'source':'original_synthetic_three_step','formal_intermediates':trajectory[1:-1],
                            'distractor_pointer':raw.index(distractor) if note is not None else None,
                            'printed_event_order':list(show)})


def _rows(seed,parents,split):
    if type(parents) is not int or not 27<=parents<=405 or parents%27:
        raise ValueError('choose a multiple of 27 parents between 27 and 405')
    rng=Random(f'vm-original-three-step-contrast/v1/{split}/{seed}')
    dev=split=='dev'
    out=[]; seen=set()
    for i in range(parents):
        block,j=divmod(i,27)
        first=TRIPLES[j]
        change=block%3
        rotate=1 if (block//3)%2==0 else 2
        second=tuple(OPS[(OPS.index(op)+rotate)%3] if k==change else op for k,op in enumerate(first))
        show=PRINTER_ORDERS[(j+block)%len(PRINTER_ORDERS)]
        context=PLACES[split][(j+3*block)%len(PLACES[split])]
        style=(j+block+(1 if dev else 0))%8
        for attempt in range(10000):
            # The narrow draw makes triplets with several products attainable.
            # Broad values are drawn only when both arithmetic paths can fit.
            vals=tuple(rng.sample(range(2,10) if attempt%3 else range(2,23),4))
            pos=[_state(vals,ops) for ops in (first,second)]
            if not all(0<=x<=127 for xs in pos for x in xs) or pos[0][-1]==pos[1][-1]:
                continue
            distraction=(rng.choice([x for x in range(2,38) if x not in vals]) if (i+block)%3!=1 else None)
            pair=[_render(vals,ops,context,style,show,distraction,dev) for ops in (first,second)]
            if any(r['text'] in seen for r in pair):
                continue
            assert pair[0]['text']!=pair[1]['text']
            assert DIGITS.findall(pair[0]['text'])==DIGITS.findall(pair[1]['text'])
            break
        else:
            raise RuntimeError('bounded generation exhausted without a legal new parent')
        parent=f'original-three-{split}-{seed}-{i:04d}'
        for k,r in enumerate(pair):
            seen.add(r['text'])
            out.append(dict(id=f'{parent}-{k}',parent=parent,
                            family=f'{context[0]}_{change+1}',**r))
    assert len(out)==len(seen)==2*parents
    assert Counter(tuple(r['plan'][1::2]) for r in out)=={triple:2*parents//27 for triple in TRIPLES}
    return out


def training_rows(seed,parents=324):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')
