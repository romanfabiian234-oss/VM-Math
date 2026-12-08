"""Broader original TRAIN/dev transfer curriculum; never reads held data.

Only text is input. Indices refer to raw digit tokens; event order in the
target is chronological, not necessarily the order the digits were printed.
The expanded half adds optional private mention_roles supervision.
"""
from random import Random
import re

from vm_neural_transfer_story_data import training_rows as _legacy_train

_DOMAINS={
    'train': (
        ('the blue hopper','the green hopper','Quill','Moss','lugs','the repair rack'),
        ('the shallow bin','the deep bin','Aster','Haze','gaskets','the annex shelf'),
        ('the south counter','the north counter','Pine','Elm','springs','the other counter'),
        ('the metal caddy','the wicker caddy','Keel','Flint','studs','the upper gallery'),
        ('the first booth','the back booth','Jade','Holly','cords','the smaller table'),
        ('the lower box','the upper box','Vale','Lark','rivets','the dispatch shelf'),
        ('the wide cradle','the narrow cradle','Sedge','Dune','hinges','the practice bench'),
        ('the near station','the far station','Opal','Onyx','links','the delivery dock'),
        ('the glass case','the oak case','Grove','Cove','hooks','the side cabinet'),
        ('the eastern chute','the western chute','Beryl','Spark','brads','the idle line'),
        ('the rail cart','the canvas cart','Briar','Frost','tabs','the storage loft'),
        ('the square tray','the round tray','Tarn','Knoll','dowels','the staging cage'),
    ),
    'dev': (
        ('the pale trough','the dark trough','Beacon','Nook','shims','the paint annex'),
        ('the window drawer','the wall drawer','Fern','Rill','spacers','the front lobby'),
        ('the outer locker','the inner locker','Gull','Swan','bearings','the packing shed'),
        ('the cedar chest','the maple chest','Crane','Heron','spindles','the back gallery'),
        ('the entrance cubby','the exit cubby','Brook','Cloud','fittings','the empty alcove'),
        ('the stone pocket','the clay pocket','Torch','Reef','valves','the overflow tray'),
        ('the bench drawer','the floor crate','Slate','Fawn','couplings','the guest counter'),
        ('the shipping rack','the sorting rack','Peak','Dell','nails','the unused station'),
    ),
}
FAMILIES=('location_reciprocal','alias_crossing','backdated_prose',
          'same_sentence_other_track','neutral_location_event','same_bag_no_copy',
          'storage_return','uncertain_location')
_NUM=re.compile(r'\b[0-9]+\b')
_TAG=re.compile(r'\{(ia|ib|p|q|d)\}')


def _pick(seq, style):
    return seq[style%len(seq)]


def _capital(s):
    return s[0].upper()+s[1:]


def _initial(place,alias,noun,style,dev):
    a,b=place;x,y=alias
    if dev:
        lines=(
            f'The baseline ledger puts {{ia}} {noun} in {a} addressed as {x}, and {{ib}} in {b} addressed as {y}.',
            f'On the baseline sheet, {b} (label {y}) has {{ib}} {noun}; {a} (label {x}) has {{ia}}.',
            f'Before any logged movement, {{ia}} {noun} were counted at {a}, known as {x}, and {{ib}} at {b}, known as {y}.',
        )
    else:
        lines=(
            f'At the opening tally, {a}, tagged {x}, held {{ia}} {noun}; {b}, tagged {y}, held {{ib}}.',
            f'The label {y} identifies {b}, which held {{ib}} {noun} at opening. {x} identifies {a}, which held {{ia}}.',
            f'Before the shifts recorded below, {{ia}} {noun} were inside {a} ({x}) and {{ib}} inside {b} ({y}).',
            f'{_capital(a)} began the record with {{ia}} {noun} under the label {x}. {b.capitalize()} began with {{ib}} under {y}.',
        )
    return _pick(lines,style)


def _event(ref,noun,edge,slot,style,verb_style,dev):
    tag,fr,to=edge
    n='{'+('p' if slot==0 else 'q')+'}'
    time=_pick((('At the earlier delivery','At the subsequent delivery'),
                ('During the initial movement','During the final movement'),
                ('At the opening bell','At the later signal')) if dev else (
                ('At the first move','At the following move'),
                ('Before the midday bell','After the midday bell'),
                ('In the earlier entry','In the later entry'),
                ('During the first round','During the second round')),style)[slot]
    f=ref[fr] if fr is not None else None
    t=ref[to] if to is not None else None
    if tag=='move':
        lines=(
            f'{n} {noun} were delivered into {t} from {f}',
            f'{t} acquired {n} {noun} previously stored in {f}',
            f'a carrier transferred {n} {noun} out of {f} and into {t}',
        ) if dev else (
            f'{n} {noun} arrived at {t} from {f}',
            f'a runner took {n} {noun} from {f} and put them into {t}',
            f'{f} released {n} {noun} into {t}',
            f'{t} took delivery of {n} {noun} from {f}',
        )
    elif tag=='arrive':
        lines=(f'an outside delivery replenished {t} by {n} {noun}',
               f'{t} received {n} additional {noun} from an external parcel') if dev else (
               f'a separate supply truck added {n} {noun} to {t}',
               f'{n} fresh {noun} went into {t} from the outside storeroom')
    elif tag=='remove':
        lines=(f'a carrier permanently removed {n} {noun} from {f} to external disposal',
               f'an outbound waste basket received {n} {noun} from {f}; nothing was returned') if dev else (
               f'{n} {noun} from {f} went into external waste and were not returned',
               f'a worker discarded {n} {noun} taken from {f}')
    else:
        assert tag=='unknown'
        lines=(f'{n} {noun} were moved between {ref[0]} and {ref[1]}, but neither source nor destination was entered',
               f'the record says {n} {noun} changed places between {ref[0]} and {ref[1]} without identifying the origin') if not dev else (
               f'the transfer docket lists {n} {noun} exchanged by {ref[0]} and {ref[1]} without naming the origin',
               f'{n} {noun} crossed between {ref[0]} and {ref[1]}, with the direction field blank')
    return time+', '+_pick(lines,verb_style)


def _query(target,noun,style,dev):
    lines=(
       f'Taking the inventory immediately after the latter entry, what count of {noun} belongs to {target}?',
       f'Give the closing quantity of {noun} physically in {target}.',
       f'When both listed movements were complete, how many {noun} were in {target}?',
       f'What inventory count did {target} reach after those two movements?',
    ) if dev else (
       f'How many {noun} are in {target} after both logged moves?',
       f'After the later event, what is the actual number of {noun} at {target}?',
       f'What is the resulting inventory of {noun} for {target}?',
       f'Looking only at {target}, what count of {noun} remains after the events?',
       f'What count of {noun} belongs to {target} once both moves are finished?',
    )
    return _pick(lines,style)


def _simulate(e,vals):
    # Independent inventory replay using unit tokens rather than signed formulas.
    bags=[[object() for _ in range(vals[k])] for k in ('ia','ib')]
    for (tag,src,dst),k in zip(e,('p','q'),strict=True):
        amt=vals[k]
        if tag=='arrive':
            bags[dst].extend(object() for _ in range(amt))
        elif tag in ('move','remove'):
            if len(bags[src])<amt:
                return None
            taken=[bags[src].pop() for _ in range(amt)]
            if tag=='move':
                bags[dst].extend(taken)
        else:
            raise ValueError('unresolved event cannot be simulated')
    sizes=tuple(map(len,bags))
    return sizes if max(sizes)<=31 else None


def _render(parts,vals):
    physical=[]
    def slot(m):
        physical.append(m[1])
        return str(vals[m[1]])
    raw=_TAG.sub(slot,' '.join(parts))
    nums=list(map(int,_NUM.findall(raw)))
    assert 4<=len(nums)<=5 and len(set(physical))==len(physical)
    assert nums==[vals[k] for k in physical]
    return raw,nums,physical


def _one(ctx,vals,edges,who,status,style,verbs,qstyle,dev,family,follow):
    p0,p1,a0,a1,noun,noise=ctx
    places=(p0,p1);aliases=(a0,a1)
    initial=_initial(places,aliases,noun,style,dev)
    if family in ('alias_crossing','same_bag_no_copy','uncertain_location'):
        refs=(aliases,places)
        target=places[who] if family=='alias_crossing' and follow else aliases[who]
    else:
        refs=(places,aliases if style%2 else places)
        target=aliases[who] if style%2 else places[who]
    es=[_event(refs[i],noun,e,i,style,verbs[i],dev) for i,e in enumerate(edges)]
    if family=='same_sentence_other_track':
        j=style%2
        unrelated=f'at {noise}, a separate unopened lot held {{d}} {noun} and never entered either tracked stock'
        es[j]=(unrelated[0].upper()+unrelated[1:]+'; meanwhile, '+es[j][0].lower()+es[j][1:]
               if style%4<2 else es[j]+', while '+unrelated)
        body=[initial,es[0]+'.',es[1]+'.']
    else:
        body=[initial,es[0]+'.',es[1]+'.']
        if family=='backdated_prose':
            body=[es[1]+'.',initial,es[0]+'.']
        elif family=='storage_return' and style%2:
            body=[es[1]+'.',es[0]+'.',initial]
        if style%3==0:
            body.insert(style%2,(f'A separate docket for {noise} shows {{d}} {noun}; it excludes the tracked stocks.'
                                 if dev else f'An unrelated count at {noise} listed {{d}} {noun}.'))
    query=_query(target,noun,qstyle+(follow if family not in ('same_bag_no_copy','uncertain_location') else 0),dev)
    text,nums,physical=_render([*body,query],vals)
    if status=='unknown':
        return dict(text=text,plan=None,answer=None,status=status,mention_roles=['unknown']*len(nums))
    ini=('ia','ib')[who]
    signs=[int(e[2]==who)-int(e[1]==who) for e in edges]
    j,k,l=map(physical.index,(ini,'p','q'))
    answer=nums[j]+signs[0]*nums[k]+signs[1]*nums[l]
    expected=_simulate(edges,vals)
    assert expected and expected[who]==answer and 0<=answer<=31
    codes={ini:'selected_initial',('ib','ia')[who]:'other_initial',
           'p':'event1','q':'event2','d':'unrelated'}
    return dict(text=text,plan=[j,signs[0],k,signs[1],l],answer=answer,status=status,
                mention_roles=[codes[z] for z in physical])


def _draw(family,ctx,vals,style,verbs,qstyle,turn,dev):
    move=lambda start:('move',start,1-start)
    orig=(move(turn),move(1-turn))
    alt=orig
    if family=='location_reciprocal' and style%2:
        orig=alt=(move(turn),move(turn))
    if family=='neutral_location_event':
        orig=alt=(('arrive',None,turn),('remove',1-turn,None))
    if family=='same_bag_no_copy':
        alt=(move(1-turn),orig[1])
    if family=='storage_return':
        # Unequal quantities after storage: the later factual return
        # does not undo the full first move.
        orig=alt=(move(turn),move(1-turn))
    if family=='uncertain_location':
        alt=(('unknown',None,None),orig[1])
        possible=[_simulate((move(i),orig[1]),vals) for i in (0,1)]
        if None in possible or possible[0][turn]==possible[1][turn]:
            return None
    if _simulate(orig,vals) is None:
        return None
    if family!='uncertain_location' and _simulate(alt,vals) is None:
        return None
    first=_one(ctx,vals,orig,turn,'unique',style,verbs,qstyle,dev,family,0)
    second=_one(ctx,vals,alt,turn if family in ('same_bag_no_copy','uncertain_location') else 1-turn,
                'unknown' if family=='uncertain_location' else 'unique',style,verbs,qstyle,dev,family,1)
    if first['answer']==second['answer']:
        return None
    for r in (first,second):
        if r['answer'] is not None and str(r['answer']) in _NUM.findall(r['text']):
            return None
        r['family']=family
    return first,second


def _expanded(seed, parents, split):
    dev=split=='dev'
    rng=Random(seed ^ (0x185DAA71 if dev else 0x7C3BE92F))
    seen=set();out=[]
    for i in range(parents):
        family=FAMILIES[i%len(FAMILIES)]
        for _ in range(500):
            a,b=(rng.randrange(11,23),rng.randrange(11,23)) if dev else (
                 rng.randrange(7,23),rng.randrange(7,23))
            p,q=rng.randrange(1,8),rng.randrange(1,8)
            if family=='storage_return' and p==q:
                continue
            vals=dict(ia=a,ib=b,p=p,q=q,d=rng.choice((a,b,p,q)))
            ctx=rng.choice(_DOMAINS[split]);style=rng.randrange(120);turn=rng.randrange(2)
            verbs=(rng.randrange(12),rng.randrange(12));qstyle=rng.randrange(20)
            pair=_draw(family,ctx,vals,style,verbs,qstyle,turn,dev)
            if pair is None:
                continue
            k={r['text'] for r in pair}
            if len(k)!=2 or not seen.isdisjoint(k):
                continue
            seen.update(k)
            break
        else:
            raise RuntimeError(f'could not draw fresh feasible contrast {family}')
        if rng.randrange(2):
            pair=pair[::-1]
        parent=f'transfer-expanded-{split}-{seed}-{i:04d}'
        for tag,r in zip('ab',pair):
            out.append(dict(id=parent+'-'+tag,parent=parent,**r))
    return out


def _check(seed,parents):
    if type(seed) is not int or type(parents) is not int or not 1<=parents<=1024:
        raise ValueError('expected integer seed and 1..1024 parent groups')


def training_rows(seed,parents=256):
    """Retain first half original TRAIN and add a fresh half; two rows/group."""
    _check(seed,parents)
    n=parents//2
    old=_legacy_train(seed,n) if n else []
    return old+_expanded(seed,parents-n,'train')


def development_rows(seed,parents=32):
    """Expanded dev uses a separately authored lexical/stylistic bank."""
    _check(seed,parents)
    return _expanded(seed,parents,'dev')
