"""Original synthetic TRAIN-only digit selection with same-unit distractors."""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import re

SCENES=(
    ('garden crew','bed length','cm','hedge trial','herb trial'),
    ('ceramics class','slab thickness','mm','tile batch','model batch'),
    ('studio crew','cable length','cm','audio check','light check'),
    ('packing team','parcel mass','g','counter run','loading run'),
    ('camp staff','bottle volume','mL','morning test','evening test'),
    ('workshop team','panel width','mm','door set','display set'),
    ('deli staff','container mass','g','soup order','salad order'),
    ('service desk','cord length','cm','upstairs list','storage list'),
)
NAMES=('Ash','Bell','Crane','Dale','Ford','Glen','Holly','Ives','Jules','Kade',
       'Lane','Moss','Nell','Orr','Page','Quinn','Reed','Sage','Teal','Voss',
       'West','York','Zane','Alba','Bryn','Cato','Dee','Evan','Fenn','Gael')
ASK=(
    ('Which reading for the {g} showed the smallest {m}?',
     'Which reading for the {g} showed the largest {m}?'),
    ('For the {g} alone, which entry had the lowest {m}?',
     'For the {g} alone, which entry had the highest {m}?'),
    ('Of the {g} readings, which had the least {m}?',
     'Of the {g} readings, which had the greatest {m}?'),
    ('Look only at the {g}: what is its minimum {m}?',
     'Look only at the {g}: what is its maximum {m}?'),
    ('Which recorded {m} sits at the lower end for the {g}?',
     'Which recorded {m} sits at the upper end for the {g}?'),
    ('What was the bottom {m} reading for the {g}?',
     'What was the top {m} reading for the {g}?'),
)
FORMS=(
    'For the {g}, {person} recorded {m} as {v} {u}.',
    '{person} logged {v} {u} for {m} in the {g}.',
    'A {m} reading of {v} {u} from {person} belongs to the {g}.',
    'The {g} entry by {person} lists {v} {u} for {m}.',
    'The {m} record by {person} says {v} {u} and belongs to the {g}.',
)
RAW=re.compile(r'[0-9]+')


def _amount(rng,width):
    return rng.randrange(0 if width==1 else 10**(width-1),10**width)


def batch(seed,step,n):
    if any(type(x) is not int for x in (seed,step,n)) or step<0 or not 1<=n<=16384:
        raise ValueError('invalid sampled training batch')
    rng=Random(f'v99-text-digit-selection/{seed}/{step}/{n}')
    rows=[]
    for i in range(n):
        ix=step*n+i
        intent=ix%2
        team,metric,unit,g,h=SCENES[(ix//2+ix//17)%len(SCENES)]
        if (ix//6)%2:g,h=h,g
        size=2+(ix//2)%3
        foils=1+(ix//6)%3
        width=1+(ix//18)%3
        vals=[_amount(rng,width if ix%5 else rng.randint(1,3)) for _ in range(size)]
        extreme=max if intent else min
        phase=(ix//2)%4
        if phase==0:
            a,b=rng.sample(range(size),2)
            vals[a]=vals[b]=extreme(vals)
        for j in range(foils):
            if not j and phase in (1,2):
                ext=extreme(vals[:size])
                vals.append(min(999,ext+rng.randint(1,9)) if intent else max(0,ext-rng.randint(1,9)))
            elif not j and phase==3:
                vals.append(extreme(vals[:size]))
            else:
                vals.append(_amount(rng,width if ix%5 else rng.randint(1,3)))
        layout=list(range(size+foils));rng.shuffle(layout)
        people=rng.sample(NAMES,len(layout))
        clauses=[rng.choice(FORMS).format(g=g if j<size else h,person=p,m=metric,v=vals[j],u=unit)
                 for j,p in zip(layout,people,strict=True)]
        twist=' If tied, use the earliest reading listed.'
        query=ASK[(ix//2+ix//13)%len(ASK)][intent].format(g=g,m=metric)
        prompt=f'The {team} gathered {metric} readings. '+' '.join(clauses)+twist+' '+query
        values=list(map(int,RAW.findall(prompt)))
        eligible=[j<size for j in layout]
        assert values==[vals[j] for j in layout] and all(0<=v<=999 for v in values)
        want=extreme(v for v,ok in zip(values,eligible,strict=True) if ok)
        physical=next(j for j,(v,ok) in enumerate(zip(values,eligible,strict=True)) if ok and v==want)
        rows.append(dict(id=f'v99-train-{seed}-{step}-{i}',prompt=prompt,values=values,eligible=eligible,
                         intent=intent,answer_index=physical,domain=metric,group=g))
    rng.shuffle(rows)
    return rows


def audit(seed):
    rows=[r for step in range(24) for r in batch(seed,step,96)]
    strata=Counter(); coverage=Counter()
    for r in rows:
        vals,mask,intent=r['values'],r['eligible'],r['intent']
        eligible=[v for v,ok in zip(vals,mask,strict=True) if ok]
        ext=max if intent else min
        k=vals.index(ext(vals))
        strata[f'{intent}:{sum(mask)}:{len(vals)-sum(mask)}']+=1
        coverage['first_global_extreme_points_to_foil']+=not mask[k]
        coverage['tied_true_extremum']+=eligible.count(ext(eligible))>1
        coverage['multiple_digit_widths']+=len({len(str(v)) for v in vals})>1
    return dict(seed=seed,rows=len(rows),strata=strata,condition_coverage=coverage,
                domains=Counter(r['domain'] for r in rows),
                widths=Counter(len(str(x)) for r in rows for x in r['values']),
                target_positions=Counter(r['answer_index'] for r in rows),
                fingerprint=sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest())
