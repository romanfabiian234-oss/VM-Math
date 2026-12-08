"""Original atomic physical transfer span corpus. No arithmetic or held material."""
from collections import Counter
from random import Random
import re

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]",re.UNICODE)
TAG = re.compile(r"<([SNQID])>")
PEOPLE = {
    'train': ('Imani','Owen','Mara','Kade','Mina','Ren','Wynn','Anya','Ezra','Pippa',
              'Lena','Tariq','Ira','Rowan','Juno','Bram','Etta','Quinn','Ayla','Max'),
    'dev': ('Tova','Cleo','Basil','Flora','Della','Freya','Nolan','Miro','Vonn','Iden'),
}
PLACE = {
    'train': ('the west stall','the folding counter','the red locker','the cellar box',
              'the loading cage','the pottery cabinet','the top shelf','the enamel tray',
              'the wood crate','the canvas satchel','the print desk','the patio cart'),
    'dev': ('the cinder cupboard','the brass hopper','the lower wicker basket','the loan booth',
            'the studio chest','the north bookcase','the oak sideboard','the rear cabinet'),
}
ITEMS = {
    'train': ('pucks','slats','tags','screws','spools','rings','caps','seals','buckles','fasteners',
              'bolts','badges','rods','plugs','knobs','hinges','pins','sleeves','tubes','sheets'),
    'dev': ('fobs','saucers','dominoes','coins','tiebacks','beads','liners','stub rolls'),
}
STYLES = {
    'train': (
        ('active','<S> passed <N> {item} over to <D>.'),
        ('active','<S> handed <D> <N> {item} at closing.'),
        ('active','<S> sent <N> {item} along to <D>.'),
        ('active','<S> forwarded a bundle of <N> {item} to <D>.'),
        ('receiver','<D> accepted <N> {item} from <S>.'),
        ('receiver','<D> got <N> {item} out of the stock belonging to <S>.'),
        ('receiver','<D> took delivery of <N> {item} from <S>.'),
        ('receiver','<D> picked up <N> {item} supplied by <S>.'),
        ('passive','<N> {item} were handed over to <D> by <S>.'),
        ('passive','<N> {item} were delivered by <S> to <D>.'),
        ('passive','<D> was sent <N> {item} by <S>.'),
        ('passive','The shipment of <N> {item} was passed to <D> by <S>.'),
        ('fronted','From <S> to <D> went <N> {item}.'),
        ('fronted','To <D>, <S> carried <N> {item}.'),
        ('fronted','Into the hands of <D> went <N> {item} from <S>.'),
        ('fronted','For delivery to <D>, <S> brought <N> {item}.'),
        ('relative','The batch that <D> collected from <S> contained <N> {item}.'),
        ('relative','What <S> brought over for <D> turned out to be <N> {item}.'),
        ('relative','The handover from <S> that <D> signed for was <N> {item}.'),
        ('relative','The portion that went to <D> out of the stock kept by <S> was <N> {item}.'),
        ('symmetric_prepositions','A group of <N> {item} left <S> and arrived at <D>.'),
        ('symmetric_prepositions','<N> {item} made their way out of <S> and into <D>.'),
        ('symmetric_prepositions','<N> {item} went into <D> from <S>.'),
        ('symmetric_prepositions','From <S>, a total of <N> {item} ended up in <D>.'),
    ),
    'dev': (
        ('active','<S> supplied <D> with <N> {item} just before lunch.'),
        ('receiver','<D> took possession of <N> {item} formerly held by <S>.'),
        ('passive','A parcel containing <N> {item} was dispatched by <S> and received by <D>.'),
        ('fronted','On loan from <S> came <N> {item}, all for <D>.'),
        ('relative','There were <N> {item} in the batch <D> fetched from <S>.'),
        ('symmetric_prepositions','The relocation put <N> {item} in <D> after removing them from <S>.'),
    ),
}
INCIDENT = {
    'train': ('A separate audit lists <I> {item} in the reserve stock of <Q>.',
              'On the unrelated ledger, <Q> still had <I> {item}.',
              'The count for <Q> in the older register was <I> {item}.'),
    'dev': ('The sealed stock belonging to <Q> held <I> {item}.',
            'Last month the record for <Q> showed <I> {item}.'),
}


def _render(template, actors, ask, assigned, item, main_number, incidental, dev, variant):
    a,b=actors
    third=assigned
    parts=[]
    spans={}
    vals={'S':a,'D':b,'N':str(main_number),'I':str(incidental),'Q':third}
    pos=0
    for tag in TAG.finditer(template):
        parts.append(template[pos:tag.start()])
        name=tag.group(1)
        left=sum(map(len,parts))
        part=vals[name]
        parts.append(part)
        spans[name]=(left,left+len(part))
        pos=tag.end()
    parts.append(template[pos:])
    narrative=''.join(parts)
    question=(f'Which side of the handover did {ask} take?' if dev else
              (f'What part did {ask} have in the transfer?' if variant%2 else
               f'Who was on the opposite side of the handover from {ask}?'))
    text=narrative+' '+question
    token_matches=list(TOKEN.finditer(narrative.lower()))
    whole=TOKEN.findall(text.lower())
    assert [m.group() for m in token_matches]==whole[:len(token_matches)]
    indexes={role:[i for i,m in enumerate(token_matches) if l<=m.start()<m.end()<=r]
             for role,(l,r) in spans.items()}
    assert all(indexes.values())
    assert not set(indexes['S'])&set(indexes['D'])
    numtags=sorted((role for role in ('N','I') if role in spans),key=lambda role:spans[role][0])
    query=['S'] if ask==a else ['D']
    if 'Q' in spans and ask==third:
        query.append('Q')
    frames={'question':sorted(i for role in query for i in indexes[role]),
            'source':[indexes['S'] if role=='N' else [] for role in numtags],
            'target':[indexes['D'] if role=='N' else indexes['Q'] for role in numtags]}
    assert [m.group() for m in token_matches if m.group().isdigit()]==[vals[role] for role in numtags]
    return text,frames,numtags.index('N')


def atomic_rows(seed,parents=1536,split='train'):
    if split not in STYLES:
        raise ValueError('split must be train or dev')
    if type(parents) is not int or not 1<=parents<=8192:
        raise ValueError('parents must be 1..8192')
    dev=split=='dev'
    rng=Random(f'vm-transfer-atomic-frames/v1/{split}/{seed}')
    out=[]; seen=set()
    for n in range(parents):
        family,fmt=STYLES[split][n%len(STYLES[split])]
        locations=family=='symmetric_prepositions'
        # Person and stock/location template labels remain grammatically compatible.
        pool=PLACE[split] if locations else PEOPLE[split]
        while True:
            actors=rng.sample(pool,2)
            ask=actors[rng.randrange(2)]
            third=rng.choice([*actors,*[x for x in pool if x not in actors]]) if n%4==0 else rng.choice(actors)
            item=rng.choice(ITEMS[split])
            mag=rng.randint(2,27)
            count=mag if n%8==0 else rng.randint(2,29)
            layout=fmt
            if n%3!=1:
                inc=rng.choice(INCIDENT[split])
                layout=inc+' '+layout if n%2 else layout+' '+inc
            layout=layout.format(item=item)
            parent=f'atomic-semantic-{split}-{seed}-{n:04d}'
            pair=[]
            for j,endpoints in enumerate((actors,actors[::-1])):
                text,frames,number_ix=_render(layout,endpoints,ask,third,item,mag,count,dev,n)
                pair.append({'id':f'{parent}-{j}','parent':parent,'family':family,
                             'text':text,'frame_targets':frames,
                             'primary_number_index':number_ix,'entity_kind':'location' if locations else 'person'})
            p,q=pair
            if p['text'] in seen or q['text'] in seen: continue
            # Initial capitalization is deliberately not turned into a positional cue.
            assert p['text']!=q['text'] and Counter(TOKEN.findall(p['text'].lower()))==Counter(TOKEN.findall(q['text'].lower()))
            assert p['frame_targets']['question']!=[] and q['frame_targets']['question']!=[]
            seen.update(r['text'] for r in pair)
            out.extend(pair)
            break
    return out
