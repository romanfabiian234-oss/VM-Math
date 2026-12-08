"""Original English paired TRAIN/dev stories with exact binary transfer traces.

Only `text` belongs in the input. All quantities are unsigned integer digit
tokens, indexed left-to-right. Program events are chronological even when the
narration is not. Grounded zero effects retain the actual other-party numeral.
This file reads no held data or other corpus.
"""
from random import Random
import re


_NAMES={
    'train': ('Alba','Beno','Celia','Davin','Etta','Faris','Galen','Hana',
              'Inez','Jori','Kellen','Lina','Marek','Nila','Orla','Pavel',
              'Runa','Samil','Tessa','Vero','Yana','Zeno'),
    'dev': ('Ansel','Blythe','Cato','Della','Emir','Faye','Giselle','Hugo',
            'Imani','Jules','Keira','Lev'),
}
_ITEMS={
    'train': ('buttons','folios','clamps','dominoes','washers','labels',
              'stoppers','corks','pins','cards','reeds','screws'),
    'dev': ('fittings','medallions','stencils','buckles','badges','spools',
            'wafers','clasps'),
}
FAMILIES=('opposite_transfers','same_sender','recipient_surface','narrative_reorder',
          'factual_neutral','direction_counterfactual','equal_opening_distractor',
          'identity_or_direction_unknown')
_NUMBER=re.compile(r'\b[0-9]+\b')
_SLOT=re.compile(r'\{(ia|ib|e1|e2|z)\}')


def _slot(i):
    return ('ia','ib')[i]


def _opening(names,item,style,reverse,split):
    a,b=names
    ka,kb=_slot(0),_slot(1)
    if reverse:
        a,b=b,a;ka,kb=kb,ka
    v,w='{'+ka+'}','{'+kb+'}'
    if split=='dev':
        menu=(
            f'The starting inventory listed {v} {item} for {a} and {w} {item} for {b}.',
            f'On arrival, {a} counted {v} {item}; {b} counted {w} {item}.',
            f'{a} was in possession of {v} {item} at the outset, compared with {w} for {b}.',
            f'Before anything was exchanged, {v} {item} belonged to {a} and {w} to {b}.',
        )
    else:
        menu=(
            f'At opening, {a} had {v} {item}. {b} had {w} {item}.',
            f'{a} started with {v} {item} and {b} started with {w}.',
            f'The first count was {v} {item} for {a}, then {w} for {b}.',
            f'There were {v} {item} in {a}\'s tray and {w} {item} in {b}\'s tray before work.',
            f'Before the exchanges, {a}\'s stock was {v} {item}; {b}\'s stock was {w} {item}.',
            f'Opening counts were {v} {item} under {a}\'s name and {w} {item} under {b}\'s name.',
        )
    return menu[style%len(menu)]


def _clock(slot,style,split):
    pairs=(('Before lunch','After lunch'),('Early in the day','Later in the day'),
           ('At the first exchange','At the second exchange'),
           ('In the morning','In the afternoon'),
           ('First','Afterward')) if split=='train' else (
          ('At the initial handoff','At the subsequent handoff'),
          ('During the earlier round','During the later round'),
          ('Prior to the break','Following the break'),
          ('At the outset of the work','Toward the end of the work'))
    return pairs[style%len(pairs)][slot-1]


def _event(names,item,edge,slot,style,split,recipient=False):
    action,actor,other=edge
    x=names[actor]; y=names[other] if other is not None else None
    k='{e'+str(slot)+'}'
    clk=_clock(slot,style,split)
    if action=='transfer':
        if split=='train':
            donors=(f'{x} gave {k} {item} to {y}',f'{x} handed {y} {k} {item}',
                    f'{x} passed {k} {item} across to {y}',f'{x} sent {y} {k} {item}')
            receivers=(f'{y} received {k} {item} from {x}',f'{y} took in {k} {item} from {x}',
                       f'{k} {item} went from {x} into {y}\'s tray',f'{y} got {k} {item} from {x}')
        else:
            donors=(f'{x} delivered {k} {item} to {y}',f'{x} turned {k} {item} over to {y}',
                    f'{x} transferred {k} {item} to {y}')
            receivers=(f'{y} collected {k} {item} from {x}',f'{y} accepted {k} {item} from {x}',
                       f'The {k} {item} added to {y}\'s tray came from {x}')
        opts=receivers if recipient else donors
    elif action=='gain':
        opts=(f'{x} added {k} fresh {item} from a separate delivery',
              f'{x} stocked {k} extra {item} from outside the two trays') if split=='train' else (
              f'{x} replenished the tray with {k} {item} from a new parcel',
              f'An outside supplier delivered {k} fresh {item} to {x}')
    elif action=='remove':
        opts=(f'{x} discarded {k} {item} from their own tray',
              f'{x} used up {k} {item} from their own stock') if split=='train' else (
              f'{x} set aside {k} damaged {item} permanently outside both trays',
              f'{x} removed {k} {item} for disposal from their own inventory')
    else:
        assert action=='unassigned'
        opts=(f'{k} {item} changed hands between {x} and {y}; the log does not identify the sender',
              f'The log says {x} and {y} exchanged {k} {item} in one direction, but it does not say which')
    phrase=opts[style%len(opts)]
    return f'{clk}, {phrase[0].lower()+phrase[1:] if phrase.startswith(("The ","An ")) else phrase}.'


def _question(name,item,style,split):
    if split=='dev':
        forms=(f'What was {name}\'s count of {item} after both transactions?',
               f'Give the final number of {item} in {name}\'s own inventory.',
               f'At the close of the second event, how many {item} belonged to {name}?',
               f'How large was the closing stock of {item} for {name}?')
    else:
        forms=(f'How many {item} did {name} have after both events?',
               f'How many {item} were left in {name}\'s tray afterward?',
               f'After everything above, what was the number of {item} for {name}?',
               f'What was {name}\'s final count of {item}?',
               f'At the end, how many {item} did {name} have?',
               f'How many {item} remained for {name} after the second event?')
    return forms[style%len(forms)]


def _render(parts,vals):
    raw=' '.join(parts)
    order=[]
    def fill(m):
        name=m[1]
        assert name not in order
        order.append(name)
        return str(vals[name])
    text=_SLOT.sub(fill,raw)
    nums=list(map(int,_NUMBER.findall(text)))
    assert nums==[vals[t] for t in order]
    assert {'ia','ib','e1','e2'}<=set(order) and len(order) in (4,5)
    return text,{k:i for i,k in enumerate(order)},nums


def _delta(edge,who):
    tag,a,b=edge
    if tag=='transfer':
        return int(who==b)-int(who==a)
    if tag=='gain':return int(who==a)
    if tag=='remove':return -int(who==a)
    raise ValueError('unresolved transfer direction')


def _simulate(vals,events):
    # Independent physical item accounting, not a numerical signed-plan replay.
    trays=[[object() for _ in range(vals[k])] for k in ('ia','ib')]
    for edge,k in zip(events,('e1','e2'),strict=True):
        kind,a,b=edge; qty=vals[k]
        if kind=='gain':
            trays[a].extend(object() for _ in range(qty))
        elif kind in ('transfer','remove'):
            if len(trays[a])<qty:
                return None
            moved=[trays[a].pop() for _ in range(qty)]
            if kind=='transfer':trays[b].extend(moved)
        else:
            raise ValueError('can only simulate resolved facts')
    result=tuple(map(len,trays))
    return result if max(result)<=31 else None


def _story(names,item,vals,edges,style,split,recipient,shuffle,decoy,q,swap_opening=False):
    start=_opening(names,item,style,swap_opening,split)
    events=[_event(names,item,edge,i+1,style+2*i,split,recipient[i])
            for i,edge in enumerate(edges)]
    body=[start,*events]
    if decoy:
        aside=f'A separate unopened reserve box held {{z}} {item} and was not used.'
        body.insert(1+(style%3),aside)
    if shuffle:
        body.remove(events[1]);body.insert(0,events[1])
    return _render([*body,q],vals)


def _plan(vals,edges,target,index,nums):
    assert len(edges)==2 and target in (0,1)
    signs=[_delta(k,target) for k in edges]
    initial=index[_slot(target)]
    event1,event2=index['e1'],index['e2']
    code=[initial,signs[0],event1,signs[1],event2]
    result=nums[initial]+signs[0]*nums[event1]+signs[1]*nums[event2]
    final=_simulate(vals,edges)
    assert final is not None and final[target]==result and 0<=result<=31
    return code,result


def _group(family,names,item,vals,style,split,turn):
    trans=lambda a:('transfer',a,1-a)
    recipient=(family=='recipient_surface',bool(style%2))
    flipped=family=='narrative_reorder'
    extra=bool(style%3==0 or family=='equal_opening_distractor')
    edges=(trans(turn),trans(1-turn))
    if family=='same_sender':
        edges=(trans(turn),trans(turn))
    if family=='factual_neutral':
        edges=(('gain',turn,None),('remove',1-turn,None))
    if family=='equal_opening_distractor':
        assert vals['ia']==vals['ib'] and vals['e1']!=vals['e2']
    alt=edges
    who=(turn,1-turn)
    qs=tuple(_question(names[t],item,style+slot,split) for slot,t in enumerate(who))
    modes=('unique','unique')
    stable_style=False
    if family=='direction_counterfactual':
        alt=(trans(1-turn),edges[1])
        who=(turn,turn)
        qs=(qs[0],qs[0])
        stable_style=True
    if family=='identity_or_direction_unknown':
        who=(turn,turn)
        if style%2:
            alt=(('unassigned',0,1),edges[1])
            qs=(qs[0],qs[0])
            stable_style=True
            # Both unassigned directions must remain feasible and disagree
            # on the target. Their only ambiguity is the unrecorded sender.
            check=[_simulate(vals,(trans(t),edges[1])) for t in (0,1)]
            if any(x is None for x in check) or check[0][turn]==check[1][turn]:
                return None
        else:
            qs=(qs[0],f'The final count was requested for one of these two people, but the request does not name which. What was that person\'s closing count of {item}?')
        modes=('unique','unknown')
    fa,fb=_simulate(vals,edges),_simulate(vals,alt) if all(e[0]!='unassigned' for e in alt) else None
    if fa is None or (modes[1]=='unique' and fb is None):
        return None
    if modes[1]=='unique' and fa[who[0]]==fb[who[1]]:
        return None # each resolved sibling contrast changes the exact result
    if modes[1]=='unknown' and alt==edges and fa[0]==fa[1]:
        return None # an unnamed person would still have a determinate number
    out=[]
    for j,(ev,q,t,status) in enumerate(zip((edges,alt),qs,who,modes,strict=True)):
        text,index,nums=_story(names,item,vals,ev,style,split,recipient,flipped,
                              extra,q,swap_opening=bool(style%2))
        if status=='unique':
            plan,answer=_plan(vals,ev,t,index,nums)
        else:
            plan=answer=None
        out.append(dict(family=family,text=text,plan=plan,answer=answer,status=status))
    if stable_style:
        assert _NUMBER.findall(out[0]['text'])==_NUMBER.findall(out[1]['text'])
    return out


def _rows(seed,parents,split):
    if type(seed) is not int or type(parents) is not int or not 1<=parents<=1024:
        raise ValueError('integer seed and 1..1024 parents required')
    rng=Random(seed^(0x10F1CAD1 if split=='train' else 0x65732B9F))
    out=[]
    seen=set()
    for i in range(parents):
        family=FAMILIES[i%len(FAMILIES)]
        for _ in range(300):
            names=tuple(rng.sample(_NAMES[split],2))
            item=rng.choice(_ITEMS[split])
            opening=(rng.randrange(5,22),rng.randrange(5,22)) if split=='train' else (
                       rng.randrange(10,23),rng.randrange(10,23))
            v,w=(rng.randrange(1,7),rng.randrange(1,7)) if split=='train' else (
                  rng.randrange(2,8),rng.randrange(2,8))
            if family=='equal_opening_distractor':
                opening=(opening[0],opening[0])
                if v==w:continue
            vals=dict(ia=opening[0],ib=opening[1],e1=v,e2=w,z=rng.choice((*opening,v,w)))
            style=rng.randrange(120)
            used=_group(family,names,item,vals,style,split,rng.randrange(2))
            if used is None:
                continue
            bodies={r['text'] for r in used}
            if len(bodies)!=2 or not seen.isdisjoint(bodies):
                continue
            seen.update(bodies)
            break
        else:
            raise RuntimeError(f'could not materialize {split}/{family}/{i}')
        parent=f'transfer-{split}-{seed}-{i:04d}'
        if rng.randrange(2):used.reverse()
        for tag,row in zip('ab',used,strict=True):
            out.append(dict(id=parent+'-'+tag,parent=parent,**row))
    return out


def training_rows(seed,parents=256):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=32):
    return _rows(seed,parents,'dev')
