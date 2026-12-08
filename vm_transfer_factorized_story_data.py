"""Matched V14 story source with explicit zero and genuinely unrelated events.

The first half of parents is exact V6. Both model arms consume this same
source. Zero magnitude is not an unknown quantity and never erases known
direction; op=0 means that neither endpoint is the queried participant.
"""
from collections import defaultdict
from random import Random
import re

import vm_neural_transfer_story_frame_data as base

FAMILIES = ('factor_zero_first','factor_zero_second','factor_unrelated_focus','factor_unrelated_event_switch')
NAMES = {
    'train': (('Maris','Gabe','Nori'),('Roz','Emil','Cai'),('Beck','Ida','Miro'),('Kit','Orla','Joss')),
    'dev': (('Tilda','Amin','Piet'),('Lina','Nash','Olek')),
}
ITEMS = {'train': ('flanges','tacks','covers','ties','sleeves'), 'dev': ('couplers','grommets','collars')}
TAG = re.compile(r'<([AN])([0-4])>')


def _render(names,item,balance,events,printed,q,style,dev):
    if dev:
        opening='On the intake sheet: <A0> held <N0> {item}; <A1> held <N1>; <A2> held <N2>.'
        templates=('The early docket records <N{j}> {item} redirected from <A{s}> to <A{d}>.',
                   'At dispatch, <A{d}> took delivery of <N{j}> {item} from <A{s}>.')
    elif style%2:
        opening='<A0> started with <N0> {item}; <A1> had <N1>; <A2> had <N2>.'
        templates=('At the first count, <A{s}> transferred <N{j}> {item} to <A{d}>.',
                   'At the final count, <A{d}> received <N{j}> {item} from <A{s}>.')
    else:
        opening='The starting stock was <N0> {item} for <A0>, <N1> for <A1>, and <N2> for <A2>.'
        templates=('Before lunch, <N{j}> {item} went from <A{s}> to <A{d}>.',
                   'After lunch, <A{s}> handed over <N{j}> {item} to <A{d}>.')
    prose=[opening.format(item=item)]
    for j in printed:
        s,d,amount=events[j]
        if amount==0:
            when=(('On the early docket','At dispatch') if dev else ('At the first count','At the final count'))[j]
            prose.append(f'{when}, the completed transfer log from <A{s}> to <A{d}> shows <N{j+3}> {item} actually moved.')
        else:
            prose.append(templates[j].format(j=j+3,item=item,s=s,d=d))
    amounts=[*balance,*(e[2] for e in events)]
    token_offset=0
    numeric={}
    global_actors=defaultdict(list)
    narration=[]
    for sentence in prose:
        last=0; rendered=''; marked=[]
        for m in TAG.finditer(sentence):
            rendered+=sentence[last:m.start()]
            kind,ix=m[1],int(m[2]); marked.append((kind,ix,len(rendered)))
            rendered+=names[ix] if kind=='A' else str(amounts[ix])
            last=m.end()
        rendered+=sentence[last:]
        loc={m.start():token_offset+k for k,m in enumerate(base.TOKEN.finditer(rendered.lower()))}
        local=defaultdict(list); nums=[]
        for kind,ix,p in marked:
            if kind=='A':
                local[ix].append(loc[p]); global_actors[ix].append(loc[p])
            else:
                nums.append(ix)
        for ix in nums:
            if ix<3:
                numeric[ix]=(len(numeric),[],local[ix])
            else:
                s,d,_=events[ix-3]; numeric[ix]=(len(numeric),local[s],local[d])
        token_offset+=len(loc); narration.append(rendered)
    nraw=[None]*5; sources=[None]*5; targets=[None]*5
    for ix,(p,s,d) in numeric.items():
        nraw[p]=amounts[ix];sources[p]=s;targets[p]=d
    query=(f'How many {item} remained with {names[q]} when dispatch was over?' if dev else
           f'How many {item} did {names[q]} have after both entries?')
    text=' '.join(narration+[query])
    tok=base.TOKEN.findall(text.lower())
    assert token_offset==len(base.TOKEN.findall(' '.join(narration).lower()))
    assert nraw==[int(t) for t in tok if t.isdigit()]

    # The positional program and exact physical inventory update are intentionally separate.
    p1,p2=[int(d==q)-int(s==q) for s,d,_ in events]
    plan=[numeric[q][0],p1,numeric[3][0],p2,numeric[4][0]]
    inventory=dict(enumerate(balance))
    for s,d,quantity in events:
        moved=inventory[s] >= quantity
        assert moved and quantity>=0 and s!=d
        inventory[s]-=quantity
        inventory[d]+=quantity
        assert all(0<=v<=31 for v in inventory.values())
    answer=inventory[q]
    k,a,l,b,m=plan
    assert nraw[k]+a*nraw[l]+b*nraw[m]==answer
    fr={'question':global_actors[q],'source':sources,'target':targets}
    assert all(tok[i]==names[q].lower() for i in fr['question'])
    assert all(0<=i<token_offset for by_number in (sources,targets) for group in by_number for i in group)
    return dict(text=text,plan=plan,answer=answer,status='unique',frame_targets=fr)


def _rows(seed,parents,split):
    if type(parents) is not int or not 2<=parents<=1024:
        raise ValueError('parents must be an integer in 2..1024')
    dev=split=='dev'
    fixed=parents//2
    inherited=(base.development_rows if dev else base.training_rows)(seed,fixed)
    rng=Random(f'transfer-factor-conditional/v1/{split}/{seed}')
    seen={r['text'] for r in inherited}
    added=[]
    for i in range(parents-fixed):
        family=FAMILIES[i%4]
        while True:
            names=list(rng.choice(NAMES[split]));rng.shuffle(names)
            item=rng.choice(ITEMS[split])
            bal=rng.sample(range(10,21),3)
            a,b,c=rng.sample(range(3),3)
            sign_sw=rng.randrange(2)
            if sign_sw: a,b=b,a
            qty1,qty2=rng.sample(range(1,6),2)
            printed=(1,0) if (i//4)%2 else (0,1)
            q1,q2=a,b
            if i%4==0:
                ev1=ev2=((b,a,0),(a,b,qty2))
            elif i%4==1:
                ev1=ev2=((b,a,qty1),(a,b,0))
            elif i%4==2:
                ev1=ev2=((b,c,qty1),(a,b,qty2))
            else:
                ev1=((b,a,qty1),(b,c,qty2))
                ev2=((b,c,qty1),(b,a,qty2))
                q2=q1
            p=[_render(names,item,bal,ev,printed,q,i//8,dev)
               for ev,q in ((ev1,q1),(ev2,q2))]
            if p[0]['text']==p[1]['text'] or p[0]['answer']==p[1]['answer'] or any(x['text'] in seen for x in p):
                continue
            parent=f'factorized-{split}-{seed}-{i:04d}'
            for j,r in enumerate(p):
                seen.add(r['text'])
                added.append(dict(id=f'{parent}-{j}',parent=parent,family=family,**r))
            break
    return [*inherited,*added]


def training_rows(seed,parents=256):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=32):
    return _rows(seed,parents,'dev')
