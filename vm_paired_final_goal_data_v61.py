"""Original oracle-prefix training pairs: change the goal, not the ledger."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from operator import add,mul,sub
from random import Random
import re

OPERATIONS=('add','sub','mul')
APPLY={'add':add,'sub':sub,'mul':mul}
SCENARIOS={
    'train': (
        ('color',('crimson container','navy container'),('red case','blue case')),
        ('floor',('upper floor station','lower floor station'),('upstairs desk','downstairs desk')),
        ('time',('daybreak pickup','after-dark pickup'),('morning collection','night collection')),
        ('trade',("loaf maker's order","shoe repairer's order"),("baker's request","cobbler's request")),
        ('age',("children's bundles","adults' bundles"),("kids' parcels","grown-ups' parcels")),
        ('direction',('northbound freight','southbound freight'),('delivery heading toward the northern border','delivery heading toward the southern border')),
    ),
    'dev': (
        ('color',('scarlet crate','emerald crate'),('red box','green box')),
        ('location',('street-level stall','high terrace stall'),('ground kiosk','elevated kiosk')),
        ('work',("flower seller's lot","book lender's lot"),("florist's batch","librarian's batch")),
    ),
}
LEDGERS={
    'train':('events ledger','dispatch tally','working inventory','service register','issue board','packet count'),
    'dev':('reservation book','shop sheet','checkpoint tally'),
}
UNITS={
    'train':('tokens','coupons','tags','passes','cards','markers'),
    'dev':('badges','seals','tickets'),
}
DIGIT=re.compile(r'[0-9]+')
WORD=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
MARK=re.compile(r'<([xabcdf])>')
LAYOUTS=tuple(permutations(('x','a','b','c')))


def _opening(book,unit,style,dev):
    if dev:
        return f'At the start, the {book} showed <x> {unit}.'
    if style%2:
        return f'The starting figure on the {book} was <x> {unit}.'
    return f'Before any update, the {book} listed <x> {unit}.'


def _prefix(unit,op,style,dev):
    variants={
       'add':('A common delivery contributes <a> more','One shared entry adds <a>'),
       'sub':('A common withdrawal takes <a> away','The clerk cancels <a> already counted'),
       'mul':('Every original item is replaced by <a> new ones','The common conversion counts every original item as <a> units'),
    }
    forms=variants[op]
    content=forms[(style+int(dev))%2]
    if op=='add':
        content+=f' {unit}'
    elif op=='sub':
        if content.endswith('away'):
            content=content.replace(' away',f' {unit} away')
        else:
            content+=f' {unit}'
    return f'Before either selection takes effect, {content[0].lower()+content[1:]} in the shared tally.'


def _branch(name,slot,unit,operation,prefix_left,style):
    amount=f'<{slot}>'
    if operation=='add':
        phrase=(f'a separate delivery adds {amount} {unit} to the shared tally' if style%2 else
                f'it receives {amount} more {unit} beyond the common count')
    elif operation=='sub' and prefix_left:
        phrase=(f'{amount} {unit} from the shared count are handed out' if style%2 else
                f'the clerk sets aside {amount} {unit} from the common balance')
    elif operation=='sub':
        phrase=(f'its full allotment is {amount} {unit}, with the common tally already in use against it' if style%2 else
                f'its limit is {amount} {unit}, and the common count has already been used against that limit')
    else:
        phrase=(f'each item in the shared tally is replaced by {amount} new {unit}' if style%2 else
                f'every item already counted yields a pack of {amount} {unit} instead')
    return f'If handling the {name}, {phrase}.'


def _question(alias,unit,op,prefix_left,style,dev):
    ask=(f'how many {unit} remain free' if op=='sub' and not prefix_left else
         f'how many {unit} are left' if op=='sub' else f'how many {unit} are counted in the end')
    if dev:
        return f'Considering the {alias}, {ask}?'
    if style%2:
        return f'For the {alias}, {ask}?'
    return f'If the {alias} is chosen, {ask}?'


def _replay(left,op,right):
    assert type(left) is type(right) is int
    return APPLY[op](left,right)


def validate_pair(a,b):
    """Checks original raw positions and bounded arithmetic without model inputs."""
    if not (a['body']==b['body'] and a['parent']==b['parent'] and a['op']==b['op']
            and a['prefix_is_left']==b['prefix_is_left'] and a['prefix_value']==b['prefix_value']):
        raise ValueError('pair must share body, prefix, operator and orientation')
    if a['question']==b['question'] or a['expected']==b['expected'] or a['final_number_index']==b['final_number_index']:
        raise ValueError('pair must have different questions, target slots and answers')
    if a['depth']!=2 or b['depth']!=2:
        raise ValueError('only two-action story prefixes are authored')
    body_hits=[(m.span(),int(m.group())) for m in DIGIT.finditer(a['body'])]
    nums=[v for _,v in body_hits]
    if not 4<=len(nums)<=5 or len(set(nums))!=len(nums):
        raise ValueError('exactly four or five distinct body numerals required')
    for row in (a,b):
        if row['prompt']!=row['body']+' '+row['question']:
            raise ValueError('prompt differs from body plus query')
        if [(m.span(),int(m.group())) for m in DIGIT.finditer(row['prompt'])]!=body_hits:
            raise ValueError('query changed physical numeric spans')
        receipt=row['provenance']
        i,j=receipt['prefix_pointers']
        k=row['final_number_index']
        if any(type(t) is not int or not 0<=t<len(nums) for t in (i,j,k)) or len({i,j,k})!=3:
            raise ValueError('invalid numeral pointer')
        prefix=_replay(nums[i],receipt['prefix_operator'],nums[j])
        val=nums[k]
        result=_replay(prefix,row['op'],val) if row['prefix_is_left'] else _replay(val,row['op'],prefix)
        if prefix!=row['prefix_value'] or not 0<=prefix<=127 or result!=row['expected'] or not 0<=result<=127:
            raise ValueError('verified arithmetic replay failed')
    return True


def _rows(seed,parents,split):
    if type(parents) is not int or not 24<=parents<=384 or parents%24:
        raise ValueError('parents must be divisible by 24 and in 24..384')
    dev=split=='dev'; rng=Random(f'vm-paired-final-goal/v61/{split}/{seed}')
    out=[];seen=set();bodies=set()
    for p in range(parents):
        block,j=divmod(p,24)
        tuple_op=OPERATIONS[(j+block)%3]
        prefix_op=OPERATIONS[(j//3+block)%3]
        prefix_left=(tuple_op!='sub' or (j//3)%2==0)
        family,names,paraphrases=SCENARIOS[split][(j+block)%len(SCENARIOS[split])]
        if (j//6+block)%2:
            names,paraphrases=names[::-1],paraphrases[::-1]
        assert all(set(x.casefold() for x in WORD.findall(n)).isdisjoint(x.casefold() for x in WORD.findall(q))
                   for n,q in zip(names,paraphrases,strict=True))
        unit=rng.choice(UNITS[split]);book=rng.choice(LEDGERS[split])
        style=j//2+block
        clauses={'x':_opening(book,unit,style,dev),'a':_prefix(unit,prefix_op,style,dev),
                 'b':_branch(names[0],'b',unit,tuple_op,prefix_left,style),
                 'c':_branch(names[1],'c',unit,tuple_op,prefix_left,style),
                 'd':'A separate errand list for another site records <d> unused clips.'}
        opening='The note compares two alternatives; only the requested one happens.'
        layout=list(LAYOUTS[j])
        if block%3==0:
            layout.insert((j+2*block)%5,'d')
        template=' '.join([opening,*(clauses[key] for key in layout)])
        assert [m[1] for m in MARK.finditer(template)]==layout
        parent=f'final-goals-v61-{split}-{seed}-{p:04d}'
        for attempt in range(5000):
            values=dict(zip('xabc',rng.sample(range(2,17) if attempt%3 else range(2,26),4),strict=True))
            if 'd' in layout:
                values['d']=rng.choice([u for u in range(2,52) if u not in values.values()])
            prefix=_replay(values['x'],prefix_op,values['a'])
            if not 1<=prefix<=127 or prefix in values.values():
                continue
            finals=[_replay(prefix,tuple_op,values[slot]) if prefix_left else
                    _replay(values[slot],tuple_op,prefix) for slot in ('b','c')]
            if not all(1<=ans<=127 for ans in finals) or finals[0]==finals[1]:
                continue
            body=MARK.sub(lambda m:str(values[m[1]]),template)
            if body in bodies:
                continue
            rows=[]
            for k,(slot,alias,expected) in enumerate(zip(('b','c'),paraphrases,finals,strict=True)):
                question=_question(alias,unit,tuple_op,prefix_left,style,dev)
                assert not DIGIT.search(question)
                assert all(n.casefold() not in question.casefold() for n in names)
                prompt=body+' '+question
                assert prompt not in seen and [int(v) for v in DIGIT.findall(prompt)]==[values[slot] for slot in layout]
                rows.append(dict(id=f'{parent}-{k}',parent=parent,body=body,question=question,prompt=prompt,
                                 prefix_value=prefix,final_number_index=layout.index(slot),op=tuple_op,
                                 operation=tuple_op,prefix_is_left=prefix_left,expected=expected,depth=2,
                                 family=family,provenance={'source':'original_synthetic_v61_train_goal_pair',
                                      'prefix_pointers':[layout.index('x'),layout.index('a')],
                                      'prefix_operator':prefix_op,'printed_slots':layout.copy(),
                                      'body_referent':names[k],'question_referent':alias,
                                      'unrelated_pointer':layout.index('d') if 'd' in layout else None}))
            assert validate_pair(*rows)
            bodies.add(body)
            seen.update(r['prompt'] for r in rows)
            if (j//3+block)%2:
                rows.reverse()
            out.extend(rows)
            break
        else:
            raise RuntimeError('could not generate bounded distinct paired final outcomes')
    return out


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=48):
    return _rows(seed,parents,'dev')


def audit(seed,parents=216):
    rows=training_rows(seed,parents)
    digest=lambda x:sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'parents':parents,'rows':len(rows),'operation':dict(Counter(r['op'] for r in rows)),
            'prefix_op':dict(Counter(r['provenance']['prefix_operator'] for r in rows)),
            'subtraction_orientation':dict(Counter('left' if r['prefix_is_left'] else 'right' for r in rows if r['op']=='sub')),
            'physical_target_positions':dict(Counter(r['final_number_index'] for r in rows)),
            'physical_target_positions_by_digit_inventory':{n:dict(Counter(r['final_number_index'] for r in rows
                if len(DIGIT.findall(r['body']))==n)) for n in (4,5)},
            'body_hash':digest([rows[k]['body'] for k in range(0,len(rows),2)]),
            'row_hash':digest(rows),'label_hash':digest([(r['id'],r['prefix_value'],r['final_number_index'],r['op'],
                             r['prefix_is_left'],r['expected']) for r in rows])}
