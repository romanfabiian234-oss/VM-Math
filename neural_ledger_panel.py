"""Multi-event question pairs: same text, different learned accounting rules."""
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random

from binding_panel import NAME_BANKS,THINGS,FRESH,split_words


@dataclass(frozen=True)
class LedgerQuestion:
    body:str
    ask:str
    signs:tuple
    answer:int


def ledger_pairs(seed,n,n_events,*,names=False,phrases=False,diverse=False):
    r=Random(seed)
    families=[]
    seen=set()
    while len(families)<n:
        people=r.sample(NAME_BANKS[int(names)],4)
        thing=r.choice(FRESH if phrases else THINGS)
        initial=dict(zip(people,r.sample(range(80,181),4),strict=True))
        ledger=[(person,None,x) for person,x in initial.items()]
        r.shuffle(ledger)
        balance=initial.copy()
        for _ in range(r.choice(n_events)):
            u=r.choice([p for p in people if balance[p]>=2])
            v=r.choice([p for p in people if p!=u])
            a=r.randint(2,min(13,balance[u]))
            balance[u]-=a
            balance[v]+=a
            ledger.append((u,v,a))
        text=[]
        for u,v,x in ledger:
            if v is None:
                options=((f"{u} had {x} {thing} in stock.",f"At first {u} held {x} {thing}.")
                    if not phrases else (f"An opening supply of {x} {thing} belonged to {u}.",))
            else:
                options=((f"{u} gave {x} {thing} to {v}.",f"{v} received {x} {thing} from {u}.",
                          f"From {u}, {v} collected {x} {thing}.")
                    if not phrases else (f"A shipment of {x} {thing} went from {u}'s stock to {v}.",
                                         f"Out of {u}'s stock, {x} {thing} were delivered to {v}."))
            if diverse and not phrases:
                extra=((f"{u} owned an opening supply of {x} {thing}.",
                        f"{x} {thing} belonged to {u} at the start.")
                        if v is None else
                        (f"{v} took a shipment of {x} {thing} from {u}.",
                         f"{u} delivered {x} {thing} to {v} from the stock.",
                         f"{x} {thing} were taken out of {u}'s supply and delivered to {v}.",
                         f"From the stock kept by {u}, {v} received {x} {thing}."))
                options=(*options,*extra)
            text.append(r.choice(options))
        story=" ".join(text)
        if story in seen:
            continue
        target=r.choice(people)
        alternate=r.choice([x for x in people if x!=target])
        if r.random()<.5:
            alternate=target
            modes=(0,r.choice((1,2)))
        else:
            modes=(r.choice((0,1,2)),)*2
        choices=[]
        for person,mode in zip((target,alternate),modes,strict=True):
            signs=[]
            for source,dest,x in ledger:
                if mode==0:
                    bit=(int(source==person) if dest is None else int(dest==person)-int(source==person))
                elif mode==1:
                    bit=int(dest==person)
                else:
                    bit=int(source==person and dest is not None)
                signs.append(bit)
            value=sum(z*x for z,(_,_,x) in zip(signs,ledger,strict=True))
            asks=((f"How many {thing} does {person} have now?",f"How many {thing} did {person} receive?",
                   f"How many {thing} did {person} give away?")
                    if not phrases else
                  (f"What is the resulting supply of {thing} for {person}?",
                   f"What is the quantity of {thing} that arrived at {person}?",
                   f"What is the sum of the {thing} sent out by {person}?"))
            question=asks[mode]
            if diverse and not phrases:
                extra=(f"Work out the supply of {thing} remaining for {person}.",
                       f"Count the total {thing} that arrived for {person}.",
                       f"Add up the {thing} that {person} sent out.")
                question=r.choice((question,extra[mode]))
            choices.append(LedgerQuestion(story,question,tuple(signs),value))
        if choices[0].answer==choices[1].answer or any(x.answer<=0 for x in choices):
            continue
        if r.random()<.5:
            choices.reverse()
        seen.add(story)
        families.append(tuple(choices))
    return families


def seal(rows):
    p=[[r.__dict__ for r in pair] for pair in rows]
    return sha256(json.dumps(p,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def quantities(q):
    numbers=[int(w) for w in split_words(q.body) if w.isdigit()]
    if len(numbers)!=len(q.signs):
        raise ValueError("one number per event required")
    return numbers
