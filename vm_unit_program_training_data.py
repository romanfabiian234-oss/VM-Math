"""Original paired quantity-to-program training/dev examples; no held readings.

`candidates` are all query-blind quantity spans. Canonical unit keys come from
exact_units.U; `program` and `answer` are target annotations, not model inputs.
"""
from fractions import Fraction as F
from random import Random
import re

from exact_units import Quantity, U, combine, spec


# Unit surface forms deliberately vary without changing dimensional labels.
_ALIASES = {u: u for u in U}
for _u, _forms in {
    'dollar': ('dollars', 'usd'), 'cent': ('cents',),
    'second': ('seconds', 'sec', 'secs'), 'minute': ('minutes', 'min', 'mins'),
    'hour': ('hours', 'hr', 'hrs'), 'foot': ('feet', 'ft'),
    'mile': ('miles', 'mi'), 'item': ('items', 'brochures', 'tickets', 'rings',
        'cans', 'cards', 'pots', 'placards', 'samples', 'caps', 'tags', 'tins',
        'tokens', 'clips', 'pouches', 'discs', 'slips', 'badges', 'saucers',
        'heaters', 'cartridges'), 'dozen': ('dozens',),
}.items():
    _ALIASES.update(dict.fromkeys(_forms, _u))

_NUMBER = re.compile(r'(?<![A-Za-z0-9])\d+(?:[/.]\d+)?(?![A-Za-z0-9])')
_SURFACE = re.compile(r' +([A-Za-z]+)(?: +per +([A-Za-z]+))?')
FAMILIES = ('count_rate_direction', 'distance_rate_direction', 'stock_in_out',
            'money_credit_debit', 'active_rate_product', 'split_duration',
            'missing_unit', 'incompatible_dimensions')
_SCENES = {
    'train': (
        ('the print cart', 'brochures', 'the loading shelf'),
        ('the booth hatch', 'tickets', 'the usher desk'),
        ('the folding crew', 'cards', 'the storage rack'),
        ('the packing counter', 'tins', 'the pick-up cart'),
        ('the wire bench', 'rings', 'the scrap drawer'),
        ('the pottery stand', 'pots', 'the return slot'),
        ('the classroom trolley', 'tags', 'the document tray'),
        ('the testing table', 'samples', 'the repair shelf'),
    ),
    'dev': (
        ('the exhibit team', 'placards', 'the guide rack'),
        ('the canteen annex', 'pouches', 'the supply tray'),
        ('the records station', 'slips', 'the lower drawer'),
        ('the repair booth', 'badges', 'the shelving unit'),
        ('the ceramics alcove', 'saucers', 'the blue bin'),
        ('the dispatch window', 'cartridges', 'the intake cage'),
    ),
}
_ROUTE = {
    'train': ('the blue van', 'the sorting shuttle', 'the tool carrier', 'the field cart'),
    'dev': ('the mobile reading room', 'the courier coach', 'the portable workshop'),
}
_ROCK = {
    'train': ('the cash tray', 'the club register', 'the ticket drawer'),
    'dev': ('the repair-room float', 'the market box', 'the visitor kiosk reserve'),
}


def source_candidates(story):
    """Return all numeric mentions using only original story characters."""
    if not isinstance(story, str):
        raise TypeError('story string required')
    out = []
    for m in _NUMBER.finditer(story):
        q = str(F(m[0]))
        suffix = _SURFACE.match(story, m.end())
        u, end = None, m.end()
        if suffix:
            one, two = suffix.groups()
            u = _ALIASES.get(one.lower())
            if u is not None:
                if two is None:
                    end = suffix.end(1)
                elif two.lower() in _ALIASES:
                    u += '/' + _ALIASES[two.lower()]
                    end = suffix.end(2)
                else:
                    u = None
        out.append(dict(id=f'q{len(out)}', start=m.start(), end=end, value=q, unit=u))
    return out


def _step(verb, l, r, unit, answer):
    return (verb, l, r, unit, str(F(answer)))


def _shape(family, a, b, scene, split, rng):
    actor, item, noise = scene
    mins = rng.choice(('minutes', 'mins'))
    hrs = rng.choice(('hours', 'hrs'))
    d = f'The earlier, separate log at {noise} listed {a} {item}.'
    # Each variant supplies structured positive labels only as author metadata.
    def variant(parts, question, step=None, reason=None):
        return parts, question, step, reason
    def rate_parts(unknown=False):
        elapsed = (f'The timer entry for that run was {b}; the unit field was blank.' if unknown
            else f'The active part of that run lasted {b} {mins}.')
        return {'l': f'For the morning order, {actor} finished {a} {item}.',
                'r': elapsed, 'z': d}
    if family == 'count_rate_direction':
        parts = rate_parts()
        return (variant(parts, f'What was the morning output in {item} per second?',
                        _step('/','l','r','item/second',F(a,60*b))),
                variant(parts, f'How many minutes of active work did each one take on average?',
                        _step('/','r','l','minute/item',F(b,a))))
    if family == 'distance_rate_direction':
        vehicle = rng.choice(_ROUTE[split])
        miles = rng.choice(('miles','mi'))
        parts = {'l': f'On the delivery leg, {vehicle} covered {a} {miles}.',
                 'r': f'The clock recorded {b} {mins} on the same leg.',
                 'z': f'An earlier route sheet showed {a} {miles} for a route that was not taken.'}
        return (variant(parts, 'What was the average speed on the delivery leg in feet per second?',
                        _step('/','l','r','foot/second',F(a*5280,60*b))),
                variant(parts, 'How many minutes did each mile take on the delivery leg?',
                        _step('/','r','l','minute/mile',F(b,a))))
    if family == 'stock_in_out':
        def parts(move):
            return {'l': f'At opening, {actor} held {a} dozen {item}.',
                'r': (f'The morning delivery added {b} {item} to that stock.' if move
                      else f'The morning order took {b} {item} from that stock.'),
                'z': f'The spare batch at {noise} contained {b} {item} and never joined the stock.'}
        q = f'How many {item} were in the working stock afterward?'
        return (variant(parts(True),q,_step('+','l','r','item',12*a+b)),
                variant(parts(False),q,_step('-','l','r','item',12*a-b)))
    if family == 'money_credit_debit':
        account = rng.choice(_ROCK[split])
        def parts(credit):
            return {'l': f'At opening, {account} held {a} dollars.',
                    'r': (f'Later an employee returned {b} cents to that same balance.' if credit
                          else f'Later an employee removed {b} cents from that same balance.'),
                    'z': f'A different balance, sealed in an envelope, also contained {b} cents.'}
        q='What was the new balance in cents?'
        return (variant(parts(True),q,_step('+','l','r','cent',100*a+b)),
                variant(parts(False),q,_step('-','l','r','cent',100*a-b)))
    if family == 'active_rate_product':
        parts = {'l': f'While running, {actor} produces {a} {item} per minute.',
                 'r': f'It ran continuously at that rate for {b} {hrs} for the current order.',
                 'z': f'Yesterday, a separate idle timer showed {b} {hrs} at {noise}.'}
        return (variant(parts,f'How many {item} came from the current order?',
                        _step('*','l','r','item',60*a*b)),
                variant(parts,f'What was the output in dozens of {item}, counting fractions of a dozen?',
                        _step('*','l','r','dozen',F(60*a*b,12))))
    if family == 'split_duration':
        def parts(extra):
            return {'l': f'The shift log put {a} {hrs} aside for {actor}.',
                    'r': (f'The supervisor added {b} {mins} to that allocation.' if extra
                          else f'The supervisor took {b} {mins} out of that allocation.'),
                    'z': f'The break-room clock showed {b} {mins} of power loss yesterday.'}
        q='How many minutes were allocated for the work after the change?'
        return (variant(parts(True),q,_step('+','l','r','minute',60*a+b)),
                variant(parts(False),q,_step('-','l','r','minute',60*a-b)))
    if family == 'missing_unit':
        q=f'How many {item} per second did the morning order average while active?'
        return (variant(rate_parts(),q,_step('/','l','r','item/second',F(a,60*b))),
                variant(rate_parts(True),q,reason='missing_unit'))
    if family == 'incompatible_dimensions':
        def parts(bad):
            return {'l': f'For the customer, {actor} supplied {a} {item}.',
                    'r': (f'For the same customer, the second station recorded {b} {mins} of work but no count.'
                          if bad else f'For the same customer, the second station supplied {b} {item}.'),
                    'z': f'Unrelated stock at {noise} contained {b} {item} for another customer.'}
        q=f'How many {item} did the two stations supply in all?'
        return (variant(parts(False),q,_step('+','l','r','item',a+b)),
                variant(parts(True),q,reason='incompatible_dimensions'))
    raise ValueError(family)


def _render(parts, order):
    story = ' '.join(parts[k] for k in order)
    span, cursor = {}, 0
    for k in order:
        end=cursor+len(parts[k])
        span[k]=(cursor,end)
        cursor=end+1
    return story,span


def _canonical(candidates, span, step, reason):
    if step is None:
        assert reason
        return None,None
    op,l,r,unit,answer=step
    def anchored(key):
        start,end=span[key]
        found=[q for q in candidates if start <= q['start'] < q['end'] <= end]
        assert len(found)==1 and found[0]['unit'] is not None
        return found[0]
    x,y=anchored(l),anchored(r)
    d1,s1=spec(x['unit'])
    d2,s2=spec(y['unit'])
    d3,s3=spec(unit)
    got=combine(Quantity(F(x['value'])*s1,d1),Quantity(F(y['value'])*s2,d2),op)
    assert got.dim==d3 and got.value/s3==F(answer)
    return dict(op=op,left_id=x['id'],right_id=y['id'],unit=unit),answer


def training_rows(seed=89137, count=None, split='train'):
    """Return two variants per parent (default 96 training, 24 development)."""
    if split not in _SCENES or type(seed) is not int:
        raise ValueError('expected integer seed and train or dev')
    if count is None:
        count=96 if split=='train' else 24
    if type(count) is not int or not 1<=count<=500:
        raise ValueError('count must be 1..500 parent groups')
    rng=Random(seed ^ (0xD6611F if split=='train' else 0x13BBA9))
    out=[]
    seen=set()
    for i in range(count):
        family=FAMILIES[i%len(FAMILIES)]
        for _ in range(300):
            a,b=(rng.randrange(6,57),rng.randrange(2,41)) if split=='train' else (rng.randrange(71,126),rng.randrange(42,68))
            scene=rng.choice(_SCENES[split])
            cohort=rng.randrange(6)
            shape=(family,a,b,scene[0],cohort)
            if shape not in seen:
                seen.add(shape)
                break
        else:
            raise RuntimeError('could not draw distinct parent')
        variants=_shape(family,a,b,scene,split,rng)
        if cohort%2:
            variants=variants[::-1]
        order=('l','r','z') if cohort<2 else ('z','r','l') if cohort<4 else ('r','l','z')
        parent=f'unit-program-{split}-{seed}-{i:03d}'
        for tag,(parts,query,gold,reason) in zip('ab',variants):
            story,spans=_render(parts,order)
            candidates=source_candidates(story)
            assert len(candidates)==3
            program,answer=_canonical(candidates,spans,gold,reason)
            out.append(dict(id=parent+'-'+tag,parent=parent,story=story,query=query,
                candidates=candidates,program=program,answer=answer,family=family,reason=reason))
    return out
