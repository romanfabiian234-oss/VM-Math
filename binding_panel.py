"""Controlled natural questions whose requested entity changes, not their story."""
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random
import re

NAME_BANKS=(
    ("mara","milo","niko","vera","zora","elin","luca","juno","tala","yara","ravi","oren"),
    ("sera","tavi","nira","arlo","kavi","dara","nola","mina","evan","lina","tova","mika"),
)
THINGS=("tickets","cards","stickers","pencils","ribbons","beads","tokens","coupons")
FRESH=("crayons","buttons","notes","stamps","pages","pebbles","baskets","marbles")
WORD=re.compile(r"[a-z]+|[0-9]+|[.?;]",re.I)


@dataclass(frozen=True)
class Example:
    story: str
    ask: str
    op: int
    left: int
    right: int
    answer: int
    family: str


def split_words(text):
    return WORD.findall(text.lower())


def panel(seed,n,*,fresh_names=False,fresh_phrases=False,transfers=True,diverse=False):
    r=Random(seed)
    out=[]
    seen=set()
    while len(out)<n:
        left,right,noise=r.sample(NAME_BANKS[int(fresh_names)],3)
        thing=r.choice(FRESH if fresh_phrases else THINGS)
        a,b,c=r.sample(range(24,100),3)
        u,v,z=r.sample(range(3,19),3)
        family="transfer" if transfers and r.random()<.45 else "holdings"
        if family=="transfer":
            init=[f"{p} had {q} {thing}." for p,q in ((left,a),(right,b),(noise,c))]
            r.shuffle(init)
            event=(f"Later {left} sent {u} {thing} to {right}." if not fresh_phrases
                   else f"A delivery of {u} {thing} went from {left}'s stock to {right}.")
            distractor=(f"{noise} set aside {z} {thing}." if not fresh_phrases
                        else f"Separately {z} {thing} were reserved by {noise}.")
            if diverse and not fresh_phrases:
                event=r.choice((event,f"{right} received {u} {thing} from {left}.",
                   f"{left} delivered {u} of the {thing} to {right}.",
                   f"From {left}, {right} took a delivery of {u} {thing}.",
                   f"{u} of the {thing} left {left} and were added to {right}'s supply."))
                distractor=r.choice((distractor,f"{noise} reserved {z} of the {thing} separately."))
            items=[event,distractor]
            r.shuffle(items)
            story=" ".join(init+items)
            labels=((left,1,a,u,a-u),(right,0,b,u,b+u))
        else:
            ops=[r.randrange(3) for _ in range(3)]
            opening=[(left,a,u,ops[0]),(right,b,v,ops[1]),(noise,c,z,ops[2])]
            def phr(p,i,k,o):
                if not fresh_phrases:
                    ordinary=(f"{p} started with {i} {thing} and gained {k}.",
                              f"{p} started with {i} {thing} and spent {k}.",
                              f"{p} keeps {i} boxes with {k} {thing} in every box.")[o]
                    if not diverse:
                        return ordinary
                    variants=((
                        f"{p} had {i} {thing}; then a further {k} were added.",
                        f"Adding {k} to the {i} {thing} raised the stock of {p}.",
                        f"{i} {thing} belonged to {p} and the total grew by {k}."),
                       (f"{p} had {i} {thing}; then their supply shrank by {k}.",
                        f"After removing {k} from {i}, {p} had fewer {thing}.",
                        f"{i} {thing} belonged to {p}, who gave away {k}."),
                       (f"{p} has {i} bundles, and the content of each bundle is {k} {thing}.",
                        f"There are {k} {thing} in each of the {i} boxes held by {p}.",
                        f"To store the {thing}, {p} fills {i} packages with {k} apiece."))[o]
                    return r.choice((ordinary,*variants))
                return (f"On top of the {i} {thing} already owned by {p}, {k} were added.",
                        f"The supply of {i} {thing} belonging to {p} shrank by {k}.",
                        f"Every one of the {i} bundles for {p} contains {k} {thing}.")[o]
            current=[phr(*q) for q in opening]
            r.shuffle(current)
            story=" ".join(current)
            def label(item):
                p,i,k,o=item
                return p,o,i,k,(i+k,i-k,i*k)[o]
            labels=tuple(map(label,opening[:2]))
        if labels[0][-1]==labels[1][-1] or story in seen:
            continue
        seen.add(story)
        indexed={int(v):i for i,v in enumerate(x for x in split_words(story) if x.isdigit())}
        asks=(f"How many {thing} does {{}} have now?" if not fresh_phrases else
              f"What is the resulting total of {thing} for {{}}?")
        if diverse and not fresh_phrases:
            asks=r.choice((asks,f"What is the total quantity of {thing} held by {{}} at the end?",
                           f"Count the total number of {thing} for {{}} after the changes."))
        rows=[Example(story,asks.format(p),o,indexed[x],indexed[y],value,family)
              for p,o,x,y,value in labels]
        if r.random()<.5:
            rows.reverse()
        out.append(tuple(rows))
    return out


def panel_hash(rows):
    lines=[[row.__dict__ for row in pair] for pair in rows]
    return sha256(json.dumps(lines,sort_keys=True,separators=(",",":")).encode()).hexdigest()
