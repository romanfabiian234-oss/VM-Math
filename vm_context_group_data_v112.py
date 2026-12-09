"""Original V112 TRAIN stories about named actors, status, and time."""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import re

DIGITS=re.compile(r'[0-9]+')
TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]")
NAMES=('Ari','Bex','Cruz','Dara','Eli','Fern','Gus','Hana','Ivo','Jin',
       'Kia','Luz','Moe','Ned','Ona','Pax','Quin','Rem','Sia','Taj','Uma','Vik','Wes','Yen','Zia')
SIZES=tuple((a,b,f) for a in range(1,6) for b in range(1,6) for f in (0,1,2) if 3<=a+b+f<=7)
SHAPES=('Of the {role}, what was the {extreme} recorded {measure}?',
        'What was the {extreme} {measure} among {role}?',
        'For {role} alone, which recorded {measure} was {extreme}?')


def _stock(rng,k):
    site,goods,actual,note,dual=rng.choice((
        ('cafe','cartons','picked up','expected to collect','empty boxes'),
        ('basket club','baskets','took home','asked to reserve','loose labels'),
        ('project room','packs','checked out','had put on hold','spare tags'),
        ('donation desk','bundles','carried away','intended to pick up','empty trays'),
    ))
    clean=f'The {site} kept confirmed handoffs separate from reservations that expired.'
    roles=(f'handoffs that happened',f'reservations that expired without collection')
    fields=(
        (f'{{x}} {actual} {{v}} {goods}.',f'For {{x}}, {{v}} {goods} went home as agreed.'),
        (f'{{x}} {note} {{v}} {goods} but never came.',f'The {{v}} {goods} held for {{x}} were not collected.'),
        (f'On a separate list, {{x}} recorded {{v}} {dual}.',f'{{x}} counted {{v}} {dual}, not any {goods}.'),
    )
    return clean,roles,fields,'count','claimed_vs_reserved'


def _time(rng,k):
    site,measure,unit,moment=rng.choice((
        ('trail crew','depth','centimeters','footbridge repair'),
        ('print room','length','millimeters','blade replacement'),
        ('sound booth','duration','seconds','mixer reset'),
        ('workshop','width','millimeters','fence adjustment'),
    ))
    clean=f'The {site} compared its own readings before and after the {moment}.'
    roles=(f'readings taken before the {moment}',f'readings taken after the {moment}')
    fields=(
        (f'{{x}} noted {{v}} {unit} in the log before the work began.',f'The original notes by {{x}}, made prior to the work, show {{v}} {unit}.'),
        (f'Only after the work was finished did {{x}} record {{v}} {unit}.',f'{{x}} entered {{v}} {unit} when the work was already complete.'),
        (f'{{x}} copied {{v}} {unit} from a different site into a separate file.',f'An outside example supplied by {{x}} reports {{v}} {unit}, not one of the own-site readings.'),
    )
    return clean,roles,fields,measure,'before_vs_after'


def _actor(rng,k):
    job,object_,measure,unit=rng.choice((
        ('measured','panels','width','millimeters'),('weighed','parcels','weight','grams'),
        ('timed','trial runs','duration','seconds'),('measured','rain barrels','volume','liters'),
    ))
    a,b,c=rng.sample(NAMES,3)
    role_a,role_b=('opening lead','late lead') if k%2 else ('early volunteer','afternoon volunteer')
    clean=f'{a} was the {role_a}, and {b} the {role_b}. The notes list who {job} each of the {object_}, not who delivered them.'
    roles=(f'readings by the {role_a}',f'readings by the {role_b}')
    fields=(
        (f'{a} {job} one delivered by {b} at {{v}} {unit}.',f'The reading of {{v}} {unit} came from {a}, on an item carried in by {{x}}.'),
        (f'{b} {job} one delivered by {a} at {{v}} {unit}.',f'On an item {{x}} brought in, {b} recorded {{v}} {unit}.'),
        (f'{c} logged an unrelated example of {{v}} {unit}.',f'The reference card from {c} says {{v}} {unit}; nobody measured it there.'),
    )
    return clean,roles,fields,measure,'actor_role'


def _status(rng,k):
    site,unit,material=rng.choice((
       ('yard','centimeters','stakes'),('costume room','centimeters','ribbons'),
       ('paper studio','millimeters','offcuts'),('rail display','millimeters','rods'),
    ))
    clean=f'At the {site}, the team measured {material} and kept notes on what it could use after inspection.'
    roles=('pieces approved for use','pieces taken out of service')
    fields=(
        (f'{{x}} approved a piece measuring {{v}} {unit}.',f'At {{v}} {unit}, the piece marked for {{x}} passed inspection.'),
        (f'{{x}} marked a {{v}} {unit} piece as unsafe and removed it.',f'Taken out of service was the piece {{x}} checked at {{v}} {unit}.'),
        (f'{{x}} used a reference ruler measuring {{v}} {unit}; it was not an inspected piece.',f'A separate demonstration sample brought by {{x}} was {{v}} {unit} and was outside these inspection records.'),
    )
    return clean,roles,fields,'length','approved_vs_removed'


FAMILIES=(_stock,_time,_actor,_status)


def batch(seed,step,n):
    if any(type(x) is not int for x in (seed,step,n)) or step<0 or not 2<=n<=96 or n%2:
        raise ValueError('require bounded even batch')
    rng=Random(f'vm-v112-narrative-context-train/{seed}/{step}/{n}')
    out=[]
    for j in range(n//2):
        k=step*(n//2)+j
        make=FAMILIES[k%len(FAMILIES)]
        intro,role,forms,measure,family=make(rng,k)
        a,b,f=SIZES[(k//4+7*(k%4))%len(SIZES)]
        categories=[0]*a+[1]*b+[2]*f
        rng.shuffle(categories)
        # Across examples, physically visible decimal widths vary, but are not
        # chosen using event role, intent, or correct output slot.
        values=rng.sample(range(1,1000 if k%5 else 100),len(categories))
        speakers=rng.sample(NAMES,len(categories))
        body=intro+' '+' '.join(rng.choice(forms[c]).format(x=x,v=v)
                     for c,v,x in zip(categories,values,speakers,strict=True))
        twins=[]
        for i in range(2):
            intent=((k//4)%2) ^ (int(k%7==0) and i)
            adjective=('smallest','largest') if (k//7)%2 else ('lowest','highest')
            question=SHAPES[(k//2+i)%len(SHAPES)].format(role=role[i],extreme=adjective[intent],measure=measure)
            prompt=body+' '+question
            mask=[c==i for c in categories]
            physical=min((j for j,ok in enumerate(mask) if ok),
                         key=lambda j:((1-2*intent)*values[j],j))
            actual=list(map(int,DIGITS.findall(prompt)))
            exact=(min,max)[intent](v for v,ok in zip(actual,mask,strict=True) if ok)
            if actual!=values or exact!=actual[physical] or len(TOKEN.findall(prompt))>192:
                raise AssertionError('physical text replay or token budget failed')
            parent=f'original-context-v112-{seed}-{step}-{j}'
            twins.append(dict(id=f'{parent}-{i}',pair_id=parent,prompt=prompt,values=values.copy(),
                              eligible=mask,intent=intent,answer_index=physical,family=family))
        if twins[0]['answer_index']==twins[1]['answer_index']:
            raise AssertionError('disjoint goals must choose distinct physical digits')
        if rng.randrange(2):
            twins.reverse()
        out.extend(twins)
    return out


def audit(seed,steps=24,n=24):
    rows=[r for step in range(1,steps+1) for r in batch(seed,step,n)]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['pair_id']==b['pair_id'] and a['values']==b['values']
        assert a['prompt'].rsplit('. ',1)[0]==b['prompt'].rsplit('. ',1)[0]
        assert not any(x and y for x,y in zip(a['eligible'],b['eligible'],strict=True))
    if len(set(r['prompt'] for r in rows))!=len(rows):
        raise ValueError('unexpected duplicate generated prompts')
    return dict(seed=seed,rows=len(rows),family=Counter(r['family'] for r in rows),
                eligible=Counter(sum(r['eligible']) for r in rows),intent=Counter(r['intent'] for r in rows),
                unequal_eligibility_pairs=sum(sum(a['eligible'])!=sum(b['eligible']) for a,b in zip(rows[::2],rows[1::2],strict=True)),
                max_tokens=max(len(TOKEN.findall(r['prompt'])) for r in rows),
                sha256=sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest())
