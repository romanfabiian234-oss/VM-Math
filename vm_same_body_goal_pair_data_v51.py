"""Original same-body training branches, each solved in exactly two steps."""
from collections import Counter
from itertools import product
from operator import add,mul,sub
from random import Random
import re

OPS=('+','-','*')
COMBOS=tuple(product(OPS,repeat=2))
APPLY={'+':add,'-':sub,'*':mul}
MARK=re.compile(r'<([xabcd])>')
DIGIT=re.compile(r'[0-9]+')
DOMAINS={
    'train': (
        ('score','school quiz scoreboard','points','Hill table','Lane table'),
        ('score','garden tournament tally','points','Maple team','Cedar team'),
        ('score','card contest board','points','Red room','Blue room'),
        ('token','festival prize account','tokens','Green window','Amber window'),
        ('credit','club rewards ledger','credits','Porch desk','Gallery desk'),
        ('token','community arcade pouch','tokens','River booth','Harbor booth'),
        ('credit','craft fair rewards account','credits','Market register','Workshop register'),
        ('credit','museum volunteer ledger','credits','North counter','South counter'),
    ),
    'dev': (
        ('score','book club contest record','marks','Atlas corner','Globe corner'),
        ('token','theater redemption wallet','coupons','Meadow station','Birch station'),
        ('credit','library rewards register','vouchers','Plaza kiosk','Courtyard kiosk'),
    ),
}


def _effect(kind,unit,op,noun,style,dev):
    """Return exact authored textual transformer where noun names the amount."""
    if dev:
        if kind=='score':
            variants={'+':f'the scorer records a bonus of {noun}', '-':f'the scorer deducts {noun}',
                      '*':f'each existing mark is revalued at {noun}'}
        else:
            variants={'+':f'the clerk deposits {noun}', '-':f'the clerk takes out {noun}',
                      '*':f'for each existing {unit[:-1]}, the clerk gives {noun} in exchange'}
    elif kind=='score':
        if style%2:
            variants={'+':f'the judge awards {noun}', '-':f'the judge docks {noun}',
                      '*':f'every point on the board is replaced by {noun}'}
        else:
            variants={'+':f'a reward increases the tally by {noun}', '-':f'a penalty reduces the tally by {noun}',
                      '*':f'the game rules set the new value of each existing point to {noun}'}
    else:
        if style%2:
            variants={'+':f'the clerk adds {noun} to the account', '-':f'the clerk removes {noun} from the account',
                      '*':f'each existing {unit[:-1]} is exchanged for {noun}'}
        else:
            variants={'+':f'a delivery puts {noun} into the tally', '-':f'a charge takes {noun} out of the tally',
                      '*':f'the replacement rule trades each existing {unit[:-1]} for {noun}'}
    return variants[op]


def _authored(kind,prop,unit,left,right,first,steps,style,dev,reverse_layout):
    common=['<x>','<a>','<b>','<c>']
    x,a,b,c=[f'{marker} {unit}' for marker in common]
    # Labels can be naturally asked about; they do not occur in quantity words.
    chosen=(left,right)
    opening=(f'Before anything happens, the {prop} shows {x}.' if dev else
             f'The opening balance in the {prop} is {x}.')
    options=f'The {left} and the {right} are alternative outcomes; only the chosen route runs.'
    early=style%6==0
    if early:
        branches=[f'If the {who} is chosen, at its opening {_effect(kind,unit,first,noun,style,dev)}.'
                  for who,noun in zip(chosen,(b,c),strict=True)]
        rule=(f'The common closing card is labeled {a}.' if dev else
              f'There is a common settlement card showing {a}.')
        amount=f'the number of {unit} shown on that card'
        close=[f'At closing, if the {who} runs, {_effect(kind,unit,operation,amount,style,dev)}.'
               for who,operation in zip(chosen,steps,strict=True)]
        clauses=[opening,options,*branches,rule,*close]
        numbered_paths=[('x',first,'b',steps[0],'a'),('x',first,'c',steps[1],'a')]
    else:
        pre=('Before either alternative begins, ' if dev else 'Before either route opens, ')
        shared=f'{pre}{_effect(kind,unit,first,a,style,dev)}.'
        branches=[f'If the {who} is chosen, after the common change {_effect(kind,unit,operation,noun,style,dev)}.'
                  for who,noun,operation in zip(chosen,(b,c),steps,strict=True)]
        if style%3==1:
            clauses=[options,*branches,opening,shared]
        elif style%3==2:
            clauses=[opening,shared,options,*branches[::-1]]
        else:
            clauses=[opening,shared,options,*branches]
        numbered_paths=[('x',first,'a',steps[0],'b'),('x',first,'a',steps[1],'c')]
    if reverse_layout:
        clauses=[clause for clause in clauses if clause!=opening]+[opening]
    if style%3!=2:
        foil=(f'The equipment register for a different event shows <d> spare pouches.' if dev else
              'A separate building checklist, unrelated to either route, lists <d> spare tags.')
        clauses.insert(2 if style%2 else 0,foil)
    if dev:
        questions=[f'What quantity of {unit} is on hand at close if the {goal} is selected?' for goal in chosen]
    elif style%2:
        questions=[f'If the {goal} runs, how many {unit} are on the closing record?' for goal in chosen]
    else:
        questions=[f'What would the ending count of {unit} be on the route through the {goal}?' for goal in chosen]
    return ' '.join(clauses),questions,numbered_paths,early


def _render(template,questions,paths,values):
    physical_order=[m[1] for m in MARK.finditer(template)]
    assert len(physical_order) in (4,5) and sorted(physical_order)==sorted(values) and len(physical_order)==len(set(physical_order))
    body=MARK.sub(lambda m:str(values[m[1]]),template)
    nums=[int(m.group()) for m in DIGIT.finditer(body)]
    assert nums==[values[key] for key in physical_order] and len(set(nums))==len(nums)
    archive=[]
    for question,chronological in zip(questions,paths,strict=True):
        i,o,j,p,k=chronological
        # Compute from the authored state transition, then separately from raw positions.
        state=values[i]
        for op,operand in ((o,j),(p,k)):
            state=APPLY[op](state,values[operand])
            if not 0<=state<=127:
                return None
        if state==0:
            return None
        plan=[physical_order.index(i),o,physical_order.index(j),p,physical_order.index(k)]
        x,s,y,t,z=plan
        text=body+' '+question
        raw=[int(m.group()) for m in DIGIT.finditer(text)]
        assert raw==nums and not DIGIT.search(question) and len({x,y,z})==3
        intermediate=APPLY[s](raw[x],raw[y])
        assert 0<=intermediate<=127 and APPLY[t](intermediate,raw[z])==state
        archive.append(dict(body=body,question=question,text=text,plan=plan,answer=state,depth=2,status='unique',
                            provenance=dict(source='original_v51_generated_body',intermediate=intermediate,
                                            physical_foil=physical_order.index('d') if 'd' in physical_order else None)))
    if archive[0]['answer']==archive[1]['answer']:
        return None
    return archive


def _rows(seed,parents,split):
    if type(parents) is not int or not 9<=parents<=270 or parents%9:
        raise ValueError('parents must be divisible by9 and in 9..270')
    rng=Random(f'vm-same-body-different-goal/v51/{split}/{seed}')
    rows=[];seen=set(); bodies=set()
    contexts=DOMAINS[split];dev=split=='dev'
    for i in range(parents):
        block,index=divmod(i,9)
        first,op=COMBOS[index]
        alt=OPS[(OPS.index(op)+1+block%2)%3]
        style=(i//2+i//9)%12
        for attempt in range(5000):
            ctx=list(contexts[(i+block+rng.randrange(len(contexts)))%len(contexts)])
            if rng.randrange(2):ctx[-2:]=ctx[-2:][::-1]
            template,questions,paths,early=_authored(*ctx,first,(op,alt),style,dev,bool(block%2))
            # Narrow counts provide support for multiplication at either stage.
            pool=range(2,10) if attempt%3 else range(2,23)
            values=dict(zip('xabc',rng.sample(pool,4),strict=True))
            if '<d>' in template:
                values['d']=rng.choice([v for v in range(2,42) if v not in values.values()])
            out=_render(template,questions,paths,values)
            if out is None or any(x['text'] in seen for x in out) or out[0]['body'] in bodies:
                continue
            break
        else:
            raise RuntimeError('could not generate a new solvable branch parent')
        parent=f'goal-v51-{split}-{seed}-{i:04d}'
        assert out[0]['body']==out[1]['body'] and out[0]['question']!=out[1]['question']
        assert out[0]['plan']!=out[1]['plan'] and out[0]['answer']!=out[1]['answer']
        assert (out[0]['plan'][:3]==out[1]['plan'][:3])!=early
        bodies.add(out[0]['body'])
        if rng.randrange(2):out.reverse()
        for j,r in enumerate(out):
            seen.add(r['text'])
            rows.append(dict(r,id=f'{parent}-{j}',parent=parent,
                             family=f'{ctx[0]}_{"early_branch" if early else "shared_first"}'))
    assert len(rows)==len(seen)==2*parents
    assert Counter(tuple(r['plan'][1::2]) for r in rows)=={c:2*parents//9 for c in COMBOS}
    return rows


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=36):
    return _rows(seed,parents,'dev')
