"""Original grounded two-step answerability contrasts; no external or held data."""
from collections import Counter
from operator import add,mul,sub
from random import Random
import re

OPERATORS={'+':add,'-':sub,'*':mul}
FAMILIES=('missing_attachment','disputed_role','ordering','conflicting_record')
STOCK={
    'train':('buttons','pouches','cards','brass pins','screws','ceramic discs','labels','ribbons'),
    'dev':('spare clasps','chips','dowels','bookmarks'),
}
SITES={
    'train':('street stall','community counter','school booth','hardware kiosk','hobby shop','backroom table'),
    'dev':('library auction','theater box office','makerspace shelf','lobby desk'),
}


def _replay(v,p):
    i,s,j,t,k=p
    assert sorted((i,j,k))==[0,1,2]
    mid=OPERATORS[s](v[i],v[j]); res=OPERATORS[t](mid,v[k])
    assert 0<=mid<=127 and 0<=res<=127
    return res


def _narrate(values,family,item,site,style,which,dev,fix):
    a,b,c=values
    if family=='missing_attachment':
        assert b!=c
        if dev:
            body=f'The {site} holds {a} full display trays of {item}, all packed to the same count. A loose heap of the same stock sits beside them. The count sheet lists {b} and {c}.'
            choice=('The labels say the former is the count in each tray and the latter is the loose count.',
                    'The labels say the latter is the count in each tray and the former is the loose count.')
            unknown='The labels identify an each-tray count and a loose count, but neither number is attached to its label.'
        else:
            body=(f'There are {a} filled packets at the {site}, plus some {item} set out loose. The note lists {b} and {c}.' if style%2
                  else f'The {site} has {a} equal bundles and a separate pile of loose {item}. The stock slip shows {b} and {c}.')
            choice=('The earlier figure is the amount inside a bundle; the later figure is the loose amount.',
                    'The later figure is the amount inside a bundle; the earlier figure is the loose amount.')
            unknown='One figure is the amount in each bundle, and the other is the loose amount. The note does not identify which is which.'
        plans=([0,'*',1,'+',2],[0,'*',2,'+',1])
        independent=(sum([b]*a)+c,sum([c]*a)+b)
        query=f'How many {item} are there altogether?'
    elif family=='disputed_role':
        if dev:
            body=f'The {site} ledger opened with {a} credits. The only entries since intake are amounts of {b} and {c}, in that order.'
            choice=('The earlier entry is a credit out and the later one is a credit in.',
                    'The earlier entry is a credit in and the later one is a credit out.')
            unknown='The closing clerk confirms one credit in and one credit out but cannot assign them to the amounts.'
        else:
            body=(f'The {site} opened with {a} credits. It recorded a movement of {b} and later a movement of {c} credits.' if style%2
                  else f'A wallet at the {site} started with {a} credits. Its two movements list {b} followed by {c}.')
            choice=('The first entry is money paid out and the second is money returned.',
                    'The first entry is money returned and the second is money paid out.')
            unknown='One entry is money paid out and one is money returned. The record has neither amount matched to its role.'
        plans=([0,'-',1,'+',2],[0,'+',1,'-',2])
        independent=(sum((a,-b,c)),sum((a,b,-c)))
        query='What is the closing balance in credits?'
    elif family=='ordering':
        if dev:
            body=f'The {site} display starts at {a} points. A penalty of {b} points and a factor of {c} apply to the live balance at their respective times.'
            choice=('The penalty was posted before the factor took effect.',
                    'The factor took effect before the penalty was posted.')
            unknown='Both were applied. The operator cannot tell which went through first.'
        else:
            body=(f'A tally at the {site} begins at {a} points. The setup includes a loss of {b} points and a {c}-fold boost to whatever balance is current then.' if style%2
                  else f'The {site} board first showed {a} points. Two changes were applied: a penalty of {b} points and a {c}-fold boost of the running total.')
            choice=('The penalty went through first, then the boost.',
                    'The boost went through first, then the penalty.')
            unknown='Both changes went through. Their written listing is not a timeline.'
        plans=([0,'-',1,'*',2],[0,'*',2,'-',1])
        independent=(sum([a-b]*c),sum([a]*c)-b)
        query='How many points did the display end with?'
    else:
        sign='+' if fix else '-'
        change='received' if fix else 'sent out'
        if dev:
            body=f'The {site} stock started at {a} {item}. The verified intake sheet says it {change} {b} in the early shift. The final entry concerns {c}.'
            choice=('The intake copy is valid: the final movement came in.',
                    'The dispatch copy is valid: the final movement went out.')
            unknown='The intake copy shows an arrival and the dispatch copy shows a departure for the same movement. Either copy may be correct, but not both.'
        else:
            body=(f'The {site} began with {a} {item}. A signed opening-shift entry says the keeper {change} {b}. The only other movement was {c}.' if style%2
                  else f'Opening stock at the {site} was {a} {item}. In the morning, the assistant {change} {b}. The disputed closing entry lists an amount of {c}.')
            choice=('The receiving clerk has the verified copy: this was an arrival.',
                    'The dispatch clerk has the verified copy: this was a departure.')
            unknown='The receiving clerk calls this an arrival; the dispatch clerk calls it a departure. The room has no verified copy to settle the direction.'
        plans=([0,sign,1,'+',2],[0,sign,1,'-',2])
        start=a+(b if fix else -b)
        independent=(sum((start,c)),sum((start,-c)))
        query=f'How many {item} were left at the site at closing?'
    prefix=(('The date stamp is unreadable. ','The archive omits the clerk name. ','') if dev else
            ('The staff name is not on the sheet. ','No date was copied into the header. ',''))
    extra=prefix[style%len(prefix)]
    readings=[_replay(values,p) for p in plans]
    assert tuple(readings)==independent and len(set(readings))==2
    positive=f'{body} {extra}{choice[which]} {query}'
    negative=f'{body} {extra}{unknown} {query}'
    for text in (positive,negative):
        assert tuple(map(int,re.findall(r'[0-9]+',text)))==values
    return (positive,negative),plans,readings


def _rows(seed,parents,split):
    if type(parents) is not int or not 4<=parents<=2048:
        raise ValueError('parents must be an integer in 4..2048')
    dev=split=='dev'
    rng=Random(f'vm-gsm8k-original-answerability/v1/{split}/{seed}')
    result=[]; seen=set()
    for i in range(parents):
        family=FAMILIES[i%4]
        which=(i//4)%2
        style=(i//8)%6
        fix=(i//8)%2
        while True:
            if family=='missing_attachment':
                a=rng.randint(2,7);b,c=rng.sample([v for v in range(2,12) if v!=a],2)
            elif family=='ordering':
                a=rng.randint(12,25); b=rng.randint(2,7)
                c=rng.choice([v for v in range(2,6) if v!=b])
            else:
                a=rng.randint(17,30);b,c=rng.sample(range(2,9),2)
            values=(a,b,c)
            texts,plans,readings=_narrate(values,family,rng.choice(STOCK[split]),rng.choice(SITES[split]),style,which,dev,fix)
            if not set(texts)&seen:
                break
        parent=f'gsm-scope-{split}-{seed}-{i:04d}'
        pair=[dict(id=f'{parent}-known',parent=parent,family=family,text=texts[0],status='unique',
                   plan=plans[which],answer=readings[which],
                   interpretations=[dict(plan=plans[which],outcome=readings[which])]),
              dict(id=f'{parent}-unknown',parent=parent,family=family,text=texts[1],status='unknown',
                   plan=None,answer=None,interpretations=[dict(plan=p,outcome=r) for p,r in zip(plans,readings)])]
        if rng.randrange(2):
            pair.reverse()
        result.extend(pair)
        seen.update(texts)
    assert len(result)==len(seen)==2*parents
    return result


def training_rows(seed,parents=256):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=32):
    return _rows(seed,parents,'dev')
