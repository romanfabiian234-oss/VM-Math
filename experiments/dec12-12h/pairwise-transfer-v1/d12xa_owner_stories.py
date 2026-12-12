"""Original actor-orientation TRAIN curriculum. Controlled diagnostic, not a
human test. Each pair reverses a single directed comparison while leaving
the quantity owner, visible values and goal fixed. Text contains no labels.
"""
from collections import Counter
from itertools import product
import d12xa_mentions as M
import d12xa_relation_frame as C
B=C.B;S=C.S;V=C.V
TRAIN=('direct','ledger','compared','asfor','return','lead','observer','notice')
DEV=('possession','relative','front','joined')
TYPES=('more','fewer','multiply','difference')
PAIRS=(('Rosalie','Bennet'),('Davin','Claudia'),('Jessa','Orlando'),('Mara','Jonas'))
def narrative(style,b,kind,inverse,rename=0,base=48,delta=3):
    n=TRAIN+DEV
    if style not in n or b not in (0,1)or kind not in TYPES:raise ValueError('contrast out of grammar')
    known,other=PAIRS[(n.index(style)+rename)%len(PAIRS)]
    left,right=(known,other)if inverse else (other,known)
    ratio=kind in ('multiply','difference')
    quantity=f'{delta} times as many'if ratio else f'{delta} {kind}'
    item=['flags','cards','models','folders','books','passes','tickets','photos','tokens','reports','cups','keys'][n.index(style)]
    verb=['packed','kept','built','filed','sorted','issued','printed','sold','held','sent','filled','cut'][n.index(style)]
    amount=f'{quantity} {item}'
    fact=f'{known} {verb} {base} {item}'
    compare=f'{left} {verb} {amount} {"as" if ratio else "than"} {right}'
    gap=kind=='difference'
    goal=f'What is the difference between their counts?'if gap else f'How many {item} did they have in total?'
    ask=False;sep='. '
    if style=='ledger':
        fact=f"{known}'s tally was {base} {item}"
        compare=f"{left}'s tally was {amount} {'as' if ratio else 'than'} {right}'s"
        if not gap:goal=f'What was the sum of their tallies?'
    elif style=='compared':
        compare=f'Compared with {right}, {left} {verb} {amount}'
        if not gap:goal=f'How many {item} did the pair have altogether?'
    elif style=='asfor':
        fact=f'As for {known}, the count was {base} {item}'
        compare=f'For {left} there were {amount} {"as" if ratio else "than"} for {right}'
    elif style=='return':
        fact=f'{base} {item} were counted by {known}'
        compare=f'{amount} were counted by {left} {"as" if ratio else "than"} by {right}'
    elif style=='lead':
        ask=True;goal='Find the difference in their totals.'if gap else 'Find the combined total.'
    elif style=='observer':
        fact=f'I recorded {known} with {base} {item}'
        compare=f'I recorded {left} with {amount} {"as" if ratio else "than"} {right}'
    elif style=='notice':
        compare=f"In relation to {right}, {left} had {amount}"
        fact=f'The count for {known} was {base} {item}'
    elif style=='possession':
        fact=f"{known}'s box held {base} {item}"
        compare=f"The box assigned to {left} held {amount} {'as' if ratio else 'than'} the one assigned to {right}"
        if not gap:goal='How many were in both boxes together?'
    elif style=='relative':
        fact=f'At closing time {base} {item} were logged under {known}'
        compare=f'The count listed for {left} was {amount} {"as" if ratio else "than"} the count listed for {right}'
    elif style=='front':
        compare=f'Using {right} as the baseline, {left} {verb} {amount}'
        fact=f'On the same day {known} {verb} exactly {base} {item}'
    elif style=='joined':
        sep=', while '
        if not gap:goal='What was the combined number?'
    clauses=(fact,compare)if b==0 else (compare,fact)
    body=sep.join(clauses)+'.'
    return (goal+' '+body if ask else body+' '+goal),known
def role(kind,inv):
    return {'more':int(inv),'fewer':1-int(inv),'multiply':2+int(inv),'difference':4+int(inv)}[kind]
def records(styles=TRAIN,rename=0,base=48,delta=3):
    if base<=delta or delta<=1 or base%delta:raise ValueError('positive integer contrast required')
    rows=[]
    for style,b,kind in product(styles,(0,1),TYPES):
        for inv in (False,True):
            prompt,owner=narrative(style,b,kind,inv,rename,base,delta)
            _,(t,ns)=S.U.normalize(prompt)
            assert ns==((base,delta)if b==0 else (delta,base))
            mentions=tuple(i for i,w in enumerate(t)if M.key(w,'ordered')==owner.lower())
            assert len(mentions)==2 and M.encode(t).after[mentions[0]]==mentions[1]
            label=6*b+role(kind,inv)
            first,d,u,v,p,cid=C.FRAMES[label]
            y=V.evaluate(first,p,*ns)
            # Independent arithmetic by solving the described relation directly.
            second={'more':base-delta if inv else base+delta,
                    'fewer':base+delta if inv else base-delta,
                    'multiply':base//delta if inv else base*delta,
                    'difference':base//delta if inv else base*delta}[kind]
            assert y==(abs(base-second)if kind=='difference'else base+second)
            rows.append(dict(t=t,ns=ns,label=label,class_id=cid,answer=y,owner=mentions,
                 known_slot=b,kind=kind,style=style,inverse=inv))
        left,right=rows[-2:]
        assert left['answer']!=right['answer'] and left['t']!=right['t'] and left['ns']==right['ns']
    return rows
def verify():
    tr=records();dev=records(DEV);allrows=tr+dev
    assert not {r['t']for r in tr}&{r['t']for r in dev}
    renamed=records(TRAIN+DEV,rename=1,base=120,delta=4)
    different=[];same=[]
    for r,z in zip(allrows,renamed,strict=True):
        assert r['label']==z['label']and r['ns']!=z['ns']and r['t']!=z['t']
        assert M.encode(r['t'])==M.encode(z['t'])
    for mode in ('anonymous','ordered','surface'):
        eq=lambda a,b:M.encode(a['t'],mode)==M.encode(b['t'],mode)
        same.append((mode,sum(eq(a,b)for a,b in zip(allrows[::2],allrows[1::2]))))
        different.append((mode,len({M.encode(r['t'],mode)for r in allrows})))
    return dict(n_train=len(tr),n_dev=len(dev),n_views=len(renamed),pairs=len(allrows)//2,identical=same,distinct=different)
