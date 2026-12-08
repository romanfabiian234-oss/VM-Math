"""Original same-body accepted/rejected/planned oracle-prefix goal pairs."""
from collections import Counter
from hashlib import sha256
from itertools import combinations,permutations
import json
from operator import add,mul,sub
from random import Random
import re

ROLES=('accepted','rejected','planned')
ROLE_INDEX={r:i for i,r in enumerate(ROLES)}
OPS=('add','sub','mul')
APPLY={'add':add,'sub':sub,'mul':mul}
PAIRS=tuple(combinations(ROLES,2))
ORDERS=tuple(permutations(ROLES))
PREFIX_SLOTS=tuple(combinations(range(5),2))
MARK=re.compile(r'<([xabcd])>')
DIGIT=re.compile(r'[0-9]+')
OPTIONS=('cedar','maple','willow','elm','spruce','oak')
DOMAINS={
    'train': (('market register','tokens'),('switchboard tally','credits'),('front counter sheet','stamps'),
              ('festival voucher log','vouchers'),('round scorecard','points'),('shared issue record','tickets')),
    'dev': (('membership ledger','passes'),('workshop clipboard','coupons'),('warehouse record','tags')),
}


def _prefix_delta(op,unit,style):
    if op=='add':
        return f'Before any option was considered, the shared tally gained <a> {unit}.'
    if op=='sub':
        return f'Before any option was considered, <a> {unit} were taken out of the shared tally.'
    return (f'Before reviewing the options, the base conversion replaced each original count unit with <a> {unit}.'
            if style%2 else f'Before any option was considered, each item on the opening tally was exchanged for <a> new {unit}.')


def _amount_effect(op,left,slot,unit,style):
    n=f'<{slot}>'
    if op=='add':
        return f'it adds {n} {unit} to the shared count' if style%2 else f'it brings in another {n} {unit}'
    if op=='sub' and left:
        return f'it takes {n} {unit} out of the shared count' if style%2 else f'it removes {n} {unit} from the checkpoint'
    if op=='sub':
        return f'its total allowance is {n} {unit}, with the shared checkpoint already used toward that limit'
    return f'it replaces each item on the shared count with {n} new {unit}' if style%2 else f'it trades every item already tallied for {n} {unit} each'


def _decision(role,name,effect,style,dev):
    if dev:
        clauses={
            'accepted':f'The committee signed and carried out the {name} change: {effect}.',
            'rejected':f'The board struck down the proposal called {name}, which was never put into practice: {effect}.',
            'planned':f'The schedule contains a future trial called {name}, not yet performed: {effect}.',
        }
    elif style%2:
        clauses={
            'accepted':f'The manager cleared the {name} option and it went ahead: {effect}.',
            'rejected':f'The manager declined the {name} option before anything was done: {effect}.',
            'planned':f'The {name} option is on the calendar for a later trial and has not happened: {effect}.',
        }
    else:
        clauses={
            'accepted':f'Only the {name} option passed the review and was actually carried out: {effect}.',
            'rejected':f'The proposal called {name} got a refusal and was shelved unexecuted: {effect}.',
            'planned':f'The proposal called {name} is scheduled as a future test from the same checkpoint: {effect}.',
        }
    return clauses[role]


def _question(role,unit,op,left,style,dev):
    outcome=(f'how many {unit} were still available' if op=='sub' and not left else f'how many {unit} remained')
    hypothetical=(f'how many {unit} would still be available' if op=='sub' and not left else f'how many {unit} would be on the tally')
    if dev:
        stems={'accepted':f'Looking only at the decision made real, {outcome}?',
               'rejected':f'Had the route that the reviewers struck out gone ahead instead, {hypothetical}?',
               'planned':f'If the calendar trial goes ahead from the earlier checkpoint, {hypothetical}?'}
    elif style%2:
        stems={'accepted':f'After what really went ahead, {outcome}?',
               'rejected':f'If the proposal that was refused had gone ahead instead, {hypothetical}?',
               'planned':f'If the later rehearsal were run from the checkpoint, {hypothetical}?'}
    else:
        stems={'accepted':f'For the option the staff followed in practice, {outcome}?',
               'rejected':f'Imagine the shelved option was carried out in its place. In that case, {hypothetical}?',
               'planned':f'Consider only the upcoming test from the same starting count. If it happens, {hypothetical}?'}
    return stems[role]


def validate_pair(a,b):
    if not (a['parent']==b['parent'] and a['body']==b['body'] and a['event_roles']==b['event_roles']
            and a['prefix_value']==b['prefix_value'] and a['operation']==b['operation']
            and a['prefix_is_left']==b['prefix_is_left']):
        raise ValueError('paired body, typed prefix and role inventory must be identical')
    if a['goal_role']==b['goal_role'] or a['final_number_index']==b['final_number_index'] or a['expected']==b['expected']:
        raise ValueError('paired goals must have distinct role, operand slot and result')
    geometry=[(m.span(),int(m.group())) for m in DIGIT.finditer(a['body'])]
    values=[v for _,v in geometry]
    if len(values)!=5 or len(set(values))!=5 or sorted(a['event_roles'])!=[-1,-1,0,1,2]:
        raise ValueError('require two precursor numbers and three distinct status event numbers')
    for row in (a,b):
        if row['prompt']!=row['body']+' '+row['question'] or [(m.span(),int(m.group())) for m in DIGIT.finditer(row['prompt'])]!=geometry:
            raise ValueError('query changed the physical body numbers')
        if row['depth']!=2 or row['goal_role'] not in (0,1,2):
            raise ValueError('unknown typed action depth or goal label')
        receipt=row['provenance']; i,j=receipt['prefix_pointers']; k=row['final_number_index']
        if any(type(z) is not int or not 0<=z<5 for z in (i,j,k)) or len({i,j,k})!=3:
            raise ValueError('invalid exact pointer')
        if [row['event_roles'][q] for q in (i,j,k)]!=[-1,-1,row['goal_role']]:
            raise ValueError('selected event role is not the requested status')
        p=APPLY[receipt['prefix_operator']](values[i],values[j]); v=values[k]
        expected=APPLY[row['operation']](p,v) if row['prefix_is_left'] else APPLY[row['operation']](v,p)
        if not 0<=p<=127 or not 0<=expected<=127 or p!=row['prefix_value'] or expected!=row['expected']:
            raise ValueError('raw numeral arithmetic replay disagrees')
    return True


def _rows(seed,parents,split):
    if type(parents) is not int or not 18<=parents<=432 or parents%18:
        raise ValueError('parents must be a multiple of 18 within 18..432')
    dev=split=='dev';rng=Random(f'vm-decision-role-v73/{split}/{seed}')
    result=[];seen=set()
    for i in range(parents):
        block,k=divmod(i,18)
        pair=PAIRS[k//6]; events=ORDERS[k%6]
        op=OPS[block%3]; prep=OPS[(k+block)%3]
        left=op!='sub' or (block//3+k)%2==0
        style=block+k
        book,unit=rng.choice(DOMAINS[split])
        options=rng.sample(OPTIONS,3)
        clauses={'x':f'At the start, the {book} shows <x> {unit}.','a':_prefix_delta(prep,unit,style)}
        slot_for=dict(zip(ROLES,'bcd',strict=True))
        for role,name in zip(ROLES,options,strict=True):
            slot=slot_for[role]
            clauses[slot]=_decision(role,name,_amount_effect(op,left,slot,unit,style),style,dev)
        intro=('Each option is an alternative applied to the same shared checkpoint; do not stack the options.'
               if dev else 'The options below are alternatives from the same checkpoint, not consecutive changes.')
        slots=set(PREFIX_SLOTS[(block*3+k//3)%len(PREFIX_SLOTS)])
        history=iter(('x','a') if (k//6+block)%2 else ('a','x'))
        proposal=iter(slot_for[e] for e in events)
        layout=[next(history) if j in slots else next(proposal) for j in range(5)]
        template=' '.join([intro,*(clauses[slot] for slot in layout)])
        assert [m[1] for m in MARK.finditer(template)]==layout
        for attempt in range(5000):
            upper=13 if attempt%3 else 24
            values=dict(zip('xabcd',rng.sample(range(2,upper),5),strict=True))
            prefix=APPLY[prep](values['x'],values['a'])
            if not 1<=prefix<=127 or prefix in values.values():
                continue
            answers={role:APPLY[op](prefix,values[slot]) if left else APPLY[op](values[slot],prefix)
                     for role,slot in slot_for.items()}
            if not all(1<=n<=127 for n in answers.values()) or len(set(answers.values()))!=3:
                continue
            body=MARK.sub(lambda m:str(values[m[1]]),template)
            if body not in seen:
                seen.add(body)
                break
        else:
            raise RuntimeError('could not produce bounded, distinct status alternatives')
        reverse_map={slot:ROLE_INDEX[role] for role,slot in slot_for.items()}
        event_roles=[reverse_map.get(slot,-1) for slot in layout]
        parent=f'decision-v73-{split}-{seed}-{i:04d}'
        target=[]
        for j,role in enumerate(pair):
            question=_question(role,unit,op,left,style,dev)
            target.append(dict(id=f'{parent}-{j}',parent=parent,body=body,question=question,prompt=body+' '+question,
                               prefix_value=prefix,final_number_index=layout.index(slot_for[role]),
                               operation=op,prefix_is_left=left,depth=2,expected=answers[role],
                               event_roles=event_roles.copy(),goal_role=ROLE_INDEX[role],
                               family=f'{"_".join(pair)}_{style%2}',
                               provenance={'source':'original_v73_synthetic_decision_goal','prefix_operator':prep,
                                           'prefix_pointers':[layout.index('x'),layout.index('a')],
                                           'printed_option_roles':list(events)}))
        assert validate_pair(*target)
        if style%2:target.reverse()
        result.extend(target)
    assert len(result)==2*parents and len({r['prompt'] for r in result})==len(result)
    return result


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')


def audit(seed,parents=216):
    r=training_rows(seed,parents)
    hs=lambda x:sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'rows':len(r),'parents':parents,'goals':dict(Counter(x['goal_role'] for x in r)),
            'ops':dict(Counter(x['operation'] for x in r)),
            'subtraction_sides':dict(Counter(str(x['prefix_is_left']) for x in r if x['operation']=='sub')),
            'printed_status_permutations':len({tuple(x['provenance']['printed_option_roles']) for x in r}),
            'accepted_relative_print_index':dict(Counter(x['provenance']['printed_option_roles'].index('accepted') for x in r[::2])),
            'event_roles':dict(Counter(role for x in r for role in x['event_roles'])),
            'row_sha256':hs(r),'label_sha256':hs([(x['id'],x['goal_role'],x['final_number_index'],x['event_roles'],x['expected']) for x in r])}
