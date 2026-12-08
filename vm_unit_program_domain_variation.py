"""TRAIN/dev-only paired domain variation for exact binary quantity programs.

No fixture readers, held sources, model dependencies, or gold-guided inventory.
The public inventory is derived from the story alone. `program` and `answer`
are training targets and must be removed from model inputs.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from random import Random
import re

from exact_units import Quantity, U, combine, spec

FAMILIES = (
    'rate_reciprocal', 'rate_attribution', 'product_multiple', 'product_window',
    'remaining_checkpoints', 'remaining_checkpoint_unknown',
    'scaled_sum', 'total_overlap',
)
_DOMAINS = {
    'train': (
        ('the amber cart','the ash cart','springs','the loading bay','the morning delivery'),
        ('the screen bench','the handle bench','brackets','the issue desk','the noon batch'),
        ('the carpenter wagon','the glass wagon','studs','the back shed','the repair shift'),
        ('the north hoist','the east hoist','hinges','the store room','the afternoon order'),
        ('the trim crew','the facing crew','bobbin rings','the rear counter','the setup trial'),
        ('the grove station','the river station','seals','the small depot','the evening run'),
        ('the kite stand','the fern stand','charms','the end rack','the opening shift'),
        ('the plum booth','the apple booth','washers','the side cart','the night job'),
    ),
    'dev': (
        ('the white trolley','the gray trolley','fasteners','the dock shelf','the weekend delivery'),
        ('the loom cart','the sewing cart','spindles','the sample cabinet','the reserve run'),
        ('the poster crew','the stage crew','grommets','the tool chest','the late rehearsal'),
        ('the cedar stand','the birch stand','bobbins','the loft rack','the midday sample'),
        ('the brick cart','the timber cart','fittings','the marker station','the final pass'),
    ),
}
_NUMBER = re.compile(r'(?<![A-Za-z0-9])\d+(?:[./]\d+)?(?![A-Za-z0-9])')
_MOD = r'(?:(?:fresh|packed|spare|finished|usable|counted|checked|returned) +)?'
_ALIASES = {
    'dollar': ('dollars','usd'), 'cent': ('cents',),
    'second': ('seconds','sec','secs'), 'minute': ('minutes','min','mins'),
    'hour': ('hours','hr','hrs'), 'foot': ('feet','ft'), 'mile': ('miles','mi'),
    'dozen': ('dozens',), 'ratio': ('times',), 'percent': ('percent',),
    'item': ('springs','brackets','studs','hinges','bobbin rings','seals',
             'charms','washers','fasteners','spindles','grommets','bobbins','fittings'),
}
_UNIT = {k:k for k in U}
for _k, _vs in _ALIASES.items():
    _UNIT.update(dict.fromkeys(_vs,_k))
_TERMS = '|'.join(map(re.escape,sorted(_UNIT,key=lambda w:(-len(w),w))))
_SURFACE = re.compile(r' +'+_MOD+r'('+_TERMS+r')\b(?: +per +('+_TERMS+r')\b)?',re.I)


def source_candidates(story):
    """All physical digit mentions, with original half-open numeric+unit spans."""
    out=[]
    for n in _NUMBER.finditer(story):
        m=_SURFACE.match(story,n.end())
        unit,end=None,n.end()
        if m:
            a,b=m.groups()
            unit=_UNIT[a.lower()]
            if b:
                unit+='/'+_UNIT[b.lower()]
            spec(unit)
            end=m.end()
        out.append(dict(id=f'q{len(out)}',start=n.start(),end=end,value=str(F(n[0])),unit=unit))
    return out


def _choose(items, style):
    return items[style % len(items)]


def _variant(parts,query,op=None,left=None,right=None,unit=None,value=None,reason=None):
    plan=None if op is None else (op,left,right,unit,F(value))
    return parts,query,plan,reason


def _surface(family,ctx,a,b,style,rng):
    actor,other,noun,location,phase=ctx
    A=actor.capitalize()
    O=other.capitalize()
    tim=rng.choice(('minutes','mins'))
    sec=rng.choice(('seconds','secs'))
    dist=rng.choice(('feet','ft'))
    if family in ('rate_reciprocal','rate_attribution'):
        x,y=a*10,b
        l=_choose((
            f'On {phase}, {actor} covered {x} {dist} from start marker to gate.',
            f'{x} {dist} was the measured distance for {actor} in {phase}.',
            f'The distance line in the record for {actor} reads {x} {dist} for {phase}.',
            f'From marker to gate, the trip for {actor} in {phase} amounted to {x} {dist}.',
            ),style)
        def timer(who):
            return _choose((
                f'For that same trip, the timing sheet assigns {y} {tim} to {who}.',
                f'{y} {tim} is the elapsed travel time beside {who} in the {phase} log.',
                f'The observer timed {who}, rather than the parked cart, at {y} {tim}.',
                f'In the notes for {phase}, {who} spent {y} {tim} traveling.',
                ),style+2)
        z=f'An older practice route posted at {location} also lists {x} {dist}.'
        good=dict(a=l,b=timer(actor),z=z)
        q=_choose((
            f'At what average speed in feet per second did {actor} travel?',
            f'For {phase}, give the number of feet {actor} traveled per second on average.',
            f'How many feet did {actor} cover in an average second of that trip?',
            f'What was the feet-per-second pace for {actor} on {phase}?',
            ),style)
        v=_variant(good,q,'/','a','b','foot/second',F(x,60*y))
        if family=='rate_attribution':
            unrelated=_choose((
                f'For a separate trip on the same day, the timing sheet assigns {y} {tim} to {other}.',
                f'{y} {tim} is the time beside {other} on a different journey; this does not time {actor}.',
                f'The observer timed one separate excursion by {other} at {y} {tim}.',
                f'The notes give {y} {tim} of travel for {other} on a different route.',
                ),style)
            bad=dict(good,b=unrelated)
            return v,_variant(bad,q,reason='wrong_actor_duration')
        r=_choose((
            f'How many minutes per foot did the trip for {actor} average?',
            f'For {actor}, give the mean travel time in minutes for one foot.',
            f'How much travel time in minutes corresponds on average to a foot of that trip?',
            f'What was the average time per foot, in minutes, for {actor}?',
            ),style+1)
        return v,_variant(good,r,'/','b','a','minute/foot',F(y,x))
    if family in ('product_multiple','product_window'):
        x,y=6*(a//6+1),10*(b//5+1)
        rate=_choose((
            f'{A} steadily packs {x} {noun} per minute once running.',
            f'The output gauge for {actor} reads {x} {noun} per minute during actual packing.',
            f'In steady production, {x} {noun} per minute come from {actor}.',
            f'For {actor}, the posted rate when switched on is {x} {noun} per minute.',
            ),style)
        run=_choose((
            f'It stayed in production without a pause for {y} {sec} during {phase}.',
            f'The stopwatch counted {y} {sec} of active packing in {phase}.',
            f'For {phase}, {y} {sec} elapsed while actual packing was under way.',
            f'In {phase}, the productive part alone lasted {y} {sec}.',
            ),style+1)
        z=f'An earlier maintenance-only timer at {location} also showed {y} {sec}.'
        good=dict(a=rate,b=run,z=z)
        q=_choose((
            f'How many {noun} did the active run produce in {phase}?',
            f'What count came from the run for {phase}, at the stated pace?',
            f'For {phase}, how many {noun} came off {actor} while it was packing?',
            f'Give the number of {noun} packed in the active part of {phase}.',
            ),style+2)
        v=_variant(good,q,'*','a','b','item',F(x*y,60))
        if family=='product_window':
            bad=dict(good,b=_choose((
                f'The stopwatch showed {y} {sec} for setup and packing together with no split.',
                f'{y} {sec} covered both calibration and actual packing in {phase}; their individual times were not entered.',
                f'From preparation to shutoff, {y} {sec} elapsed, and nobody logged when production began.',
                f'The timeline assigns {y} {sec} to the whole event, including standby and packing, without separate durations.',
                ),style))
            return v,_variant(bad,q,reason='unseparated_active_window')
        q2=_choose((
            f'How many dozen {noun}, including partial dozens, did the active run yield?',
            f'Report the count from the active part in dozens of {noun}.',
            f'Express the packing output for {phase} in dozens, without rounding.',
            f'What is the packing output in dozens of {noun} for {phase}?',
            ),style)
        return v,_variant(good,q2,'*','a','b','dozen',F(x*y,720))
    if family in ('remaining_checkpoints','remaining_checkpoint_unknown'):
        dollars=rng.choice(('dollars','dollars','USD'))
        bal=lambda obj:_choose((
            f'After the earlier receipts were settled, the counted balance for {obj} was {a} {dollars}.',
            f'{a} {dollars} was the cash actually on hand for {obj} at the checkpoint after earlier payments.',
            f'The checkpoint entry lists {a} {dollars} remaining in the cashbox for {obj}.',
            f'At recount time, the cashier logged {a} {dollars} in the cashbox for {obj}.',
            ),style)
        fee=lambda obj:_choose((
            f'As its next payment after the count, {obj} paid {b} cents for packing twine.',
            f'A twine receipt puts the charge of {b} cents for {obj} after the checkpoint.',
            f'Only after counting the cash did the cashier pay {b} cents for twine from the box for {obj}.',
            f'The next event in the ledger for {obj} was an actual cash payment of {b} cents for twine.',
            ),style+1)
        def ask(obj):
            return _choose((
                f'How many cents remained for {obj} right after paying for twine?',
                f'Give the balance in cents for {obj} just after the twine purchase.',
                f'What amount was left in the box for {obj}, in cents, after that twine receipt?',
                f'In cents, what was still on hand for {obj} immediately after paying for twine?',
                ),style+2)
        base=dict(a=bal(actor),b=fee(actor),z=f'A petty-cash tray at {location} separately held {a} {dollars}.')
        v=_variant(base,ask(actor),'-','a','b','cent',100*a-b)
        if family=='remaining_checkpoint_unknown':
            bad=dict(base,b=_choose((
                f'The twine receipt for {actor} shows {b} cents but does not say whether it was paid before or after the cash was counted.',
                f'For {actor}, the cashier entered {b} cents for twine on an undated line; it may predate the checkpoint.',
                f'The twine payment was {b} cents, but its entry could fall on either side of the count for {actor}.',
                f'The record shows {b} cents for twine for {actor} without saying if that payment is already reflected in the checkpoint.',
                ),style))
            # Ask for a state after both facts, not for the prior temporal event:
            # if the payment preceded the count the actual remaining amount is the checkpoint.
            q=_choose((
                f'How many cents remained for {actor} after the count and the twine payment had both occurred?',
                f'Give the cash left for {actor} in cents once both the counted checkpoint and twine payment had happened.',
                f'In cents, what was left for {actor} when both the checkpoint and paying for twine were in the past?',
                f'What balance in cents followed both the cash count and the twine payment for {actor}?',
                ),style+2)
            return _variant(base,q,'-','a','b','cent',100*a-b),_variant(bad,q,reason='checkpoint_order_unknown')
        both=dict(base,c=bal(other),d=fee(other))
        return (_variant(both,ask(actor),'-','a','b','cent',100*a-b),
                _variant(both,ask(other),'-','c','d','cent',100*a-b))
    if family in ('scaled_sum','total_overlap'):
        first=_choose((
            f'At the checkpoint, the crate for {actor} held {a} dozen {noun}.',
            f'{a} dozen {noun} were counted in the first shipment for {actor}.',
            f'The first shipment for {actor} was inventoried at {a} dozen {noun}.',
            f'On arriving, the first shipment for {actor} brought {a} dozen {noun}.',
            ),style)
        second=_choose((
            f'A different shipment contributed {b} fresh {noun} for {actor} from another workshop.',
            f'The other source sent {b} packed {noun} for {actor} without repeating the first shipment.',
            f'A separate, nonoverlapping batch contained {b} spare {noun} assigned to {actor}.',
            f'{b} usable {noun} arrived in the second batch for {actor}, none from the first delivery.',
            ),style+1)
        good=dict(a=first,b=second,z=f'An unrelated shelf at {location} held {b} spare {noun} for {other}.')
        q=_choose((
            f'How many distinct {noun} were in the two shipments for {actor} together?',
            f'Count each item once: what was the combined number of {noun} sent to {actor}?',
            f'Across both batches for {actor}, how many individual {noun} were there?',
            f'Give the total number of individual {noun} in those two shipments for {actor}.',
            ),style+2)
        v=_variant(good,q,'+','a','b','item',12*a+b)
        if family=='total_overlap':
            bad=dict(good,b=_choose((
                f'The second batch is listed as {b} fresh {noun} for {actor}, including some already counted in the first batch; the duplicate count is not known.',
                f'A second list has {b} packed {noun} for {actor}. Some physically reappear on the first list but the shared count was never noted.',
                f'{b} spare {noun} appear on the second roster for {actor}. The records flag overlap with the first roster without giving its size.',
                f'The other inventory reads {b} usable {noun} for {actor}; it includes an unknown number from the first delivery.',
                ),style))
            return v,_variant(bad,q,reason='overlap_count_unknown')
        q2=_choose((
            f'How many dozens, allowing fractions, were in both batches of {noun} for {actor}?',
            f'Write the combined shipment quantity in dozens of {noun}.',
            f'In dozens of {noun}, what was the combined quantity for {actor}?',
            f'What is the total for {actor} expressed as dozens of {noun}?',
            ),style+1)
        return v,_variant(good,q2,'+','a','b','dozen',F(12*a+b,12))
    raise ValueError(family)


def _emit(parts, order):
    starts={}
    chars=0
    for k in order:
        starts[k]=(chars,chars+len(parts[k]))
        chars+=len(parts[k])+1
    return ' '.join(parts[k] for k in order),starts


def _resolve(story, starts, target):
    got=source_candidates(story)
    assert 3<=len(got)<=5 and all(q['unit'] is not None for q in got)
    if target is None:
        return got,None,None
    op,l,r,u,y=target
    def find(name):
        lo,hi=starts[name]
        candidates=[v for v in got if lo<=v['start']<v['end']<=hi]
        assert len(candidates)==1
        return candidates[0]
    x,z=find(l),find(r)
    d0,s0=spec(x['unit'])
    d1,s1=spec(z['unit'])
    dt,st=spec(u)
    a,b=Quantity(F(x['value'])*s0,d0),Quantity(F(z['value'])*s1,d1)
    observed=combine(a,b,op)
    assert observed.dim==dt and observed.value/st==y
    return got,dict(op=op,left_id=x['id'],right_id=z['id'],unit=u),str(y)


def variation_rows(seed, count=128, split='train'):
    """Return two rows for each of count source parents; no held access."""
    if type(seed) is not int or type(count) is not int or not 1<=count<=512 or split not in _DOMAINS:
        raise ValueError('expected integer seed/count and split train/dev')
    rng=Random(seed ^ (0xB43CF917 if split=='train' else 0x591C500B))
    out=[]
    used=set()
    public_seen=set()
    for i in range(count):
        family=FAMILIES[i%len(FAMILIES)]
        parent=f'unit-variation-{split}-{seed}-{i:03d}'
        for _ in range(150):
            a,b=(rng.randrange(6,51),rng.randrange(3,36)) if split=='train' else (
                 rng.randrange(63,111),rng.randrange(42,67))
            ctx=rng.choice(_DOMAINS[split])
            style=(i//len(FAMILIES)+rng.randrange(4))%4
            key=(family,ctx,a,b,style)
            if key in used:
                continue
            variants=_surface(family,ctx,a,b,style,rng)
            order=list(variants[0][0])
            assert set(order)==set(variants[1][0])
            rng.shuffle(order)
            if rng.randrange(2):variants=variants[::-1]
            preferred=tuple(order)
            # If the synthetic draw collides after rendering, first change
            # only sentence order in both siblings. Re-resolving offsets
            # preserves operand roles, units, answers and the pair contrast.
            for layout in (preferred,*(p for p in permutations(preferred) if p!=preferred)):
                prepared=[_emit(parts,layout) for parts,_,_,_ in variants]
                public=[(story, row[1]) for (story,_),row in zip(prepared,variants)]
                if len(set(public))!=2 or not public_seen.isdisjoint(public):
                    continue
                break
            else:
                # No ordering distinguishes this pair: redraw the whole
                # parent from the same family rather than dropping a sibling.
                continue
            for tag,(story,spans),(_,query,target,reason) in zip('ab',prepared,variants):
                candidates,program,answer=_resolve(story,spans,target)
                out.append(dict(id=parent+'-'+tag,parent=parent,family=family,story=story,query=query,
                    candidates=candidates,program=program,answer=answer,reason=reason))
            used.add(key)
            public_seen.update(public)
            break
        else:
            raise RuntimeError('unable to generate fresh paired parent')
    assert len({(r['story'],r['query']) for r in out})==len(out)
    return out


def surface_coverage(rows):
    """Case-folded, number-masked variety and field counts; no model evaluation."""
    aliases={}
    for scenes in _DOMAINS.values():
        for actor,other,noun,place,phase in scenes:
            aliases.update({actor:'<actor>',other:'<actor>',noun:'<item>',place:'<place>',phase:'<phase>'})
    words=re.compile('|'.join(map(re.escape,sorted(aliases,key=len,reverse=True))))
    def clean(s):return _NUMBER.sub('#',s.lower())
    def delex(s):return words.sub(lambda m:aliases[m[0]],clean(s))
    groups={}
    for family in FAMILIES:
        r=[x for x in rows if x['family']==family]
        groups[family]=dict(rows=len(r),queries=len({clean(x['query']) for x in r}),
          story_patterns=len({clean(x['story']) for x in r}),
          delex_query_patterns=len({delex(x['query']) for x in r}),
          delex_story_patterns=len({delex(x['story']) for x in r}),
          sources=dict(Counter(len(x['candidates']) for x in r)),
          operations=dict(Counter(x['program']['op'] if x['program'] else 'unsupported' for x in r)))
    return groups
