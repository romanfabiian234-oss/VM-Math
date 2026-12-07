"""Scratch ranker of rival mathematical directions in short comparative statements."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from collections import Counter
import numpy as np
from linear_goal import solve

# Templates intentionally have independent families for training and tests.
TEMPLATES={
    "active_more":("{a} weighs {v} {u} more than {b} .",1),
    "active_less":("{a} weighs {v} {u} less than {b} .",-1),
    "verbs_out":("{a} outweighs {b} by {v} {u} .",1),
    "of_less":("the mass of {a} is {v} {u} below that of {b} .",-1),
    "after_prefix":("by {v} {u} , {a} weighs more than {b} .",1),
    "passive_from":("compared with {a} , {b} is heavier by {v} {u} .",-1),
    "missing_pronoun":("it is {v} {u} heavier .",0),
    "named_gap":("{a} and {b} differ by {v} {u} .",0),
    "quoted":("the note says {a} weighs {v} {u} less than {b} , but that claim was withdrawn .",0),
}
HELD=("of_less","after_prefix","passive_from","missing_pronoun","named_gap","quoted")
TRAIN=("active_more","active_less","verbs_out")


@dataclass(frozen=True)
class Item:
    sentence:str
    sign:int
    expected:Q|None
    anchor:Q
    amount:Q
    swap:bool


def example(seed,family,ordinal):
    import random
    r=random.Random(seed)
    a,b=("item_"+str(z) for z in r.sample(range(10000),2))
    k=r.randrange(1,21)
    u=("g","kg")[ordinal%2]
    amount=Q(k*(1 if u=="g" else 1000))
    anchor=Q(r.randrange(25,95)*1000)
    swap=bool(ordinal%4>=2)
    sentence,sign=TEMPLATES[family]
    truth=anchor+sign*amount*(-1 if swap else 1) if sign else None
    return Item(sentence.format(a=a,b=b,v=k,u=u),sign,truth,anchor,amount,swap)


def features(text):
    tokens=text.split()
    out=Counter(f"w:{x}" for x in tokens if x.isalpha())
    ids=[i for i,x in enumerate(tokens) if re.fullmatch(r"item_\d+",x)]
    nums=[i for i,x in enumerate(tokens) if x.isdigit()]
    if len(ids)==2 and len(nums)==1:
        i,j=ids
        n=nums[0]
        out[f"num_region:{(n>i)+(n>j)}"]=1
        for at in range(i+1,j):
            if tokens[at].isalpha():
                out[f"between:{tokens[at]}"]+=1
        out["ends_in_entity"]=int(tokens[-2].startswith("item_"))
    out["bias"]=1
    return out


def induct(items,seed):
    vocab=tuple(sorted({k for e in items for k in features(e.sentence)}))
    x=np.asarray([[features(e.sentence)[w] for w in vocab] for e in items],float)
    y=np.asarray([e.sign>0 for e in items],float)
    w=np.random.default_rng(seed).normal(0,.02,len(vocab))
    for _ in range(120):
        p=1/(1+np.exp(-np.clip(x@w,-40,40)))
        w-=.6*((p-y)@x/len(x)+.01*w)
    return dict(zip(vocab,w))


def pick(text,weights):
    return 1 if sum(c*weights.get(k,0.) for k,c in features(text).items())>=0 else -1


def literal(text):
    z=set(text.split())
    return -1 if z & {"less","below"} else 1


def grammar(text):
    for family in (*TRAIN,*HELD[:3]):
        template,sign=TEMPLATES[family]
        # Match the declared positive formalization; mentions and unknowns not inferred.
        pattern=re.escape(template)
        for k,p in (("a",r"item_\d+"),("b",r"item_\d+"),
                    ("v",r"[0-9]+"),("u",r"(?:g|kg)")):
            pattern=pattern.replace(re.escape("{"+k+"}"),p)
        if re.fullmatch(pattern,text):
            return sign
    return 0


def contact(item,sign):
    # Evidence anchor and comparison then choose the other participant. An exact
    # certificate only checks the chosen interpretation, not that it is the right one.
    if not sign:
        return None
    y,x=(0,1) if item.swap else (1,0)
    got=solve(2,[({y:1},item.anchor),({0:1,1:-1},sign*item.amount)],{x:1})
    return got.answer


NAME_TOKEN=r"item_\d+"
ANN_AMOUNT=r"(?P<mag>[1-9][0-9]{0,9}) (?P<unit>g|kg)"
POLAR=r"more|less|heavier|lighter"
RELATIONS=(
    (rf"(?P<s>{NAME_TOKEN}) (?:weighs|is) {ANN_AMOUNT} (?P<p>{POLAR}) than (?P<o>{NAME_TOKEN})",False),
    (rf"compared with (?P<o>{NAME_TOKEN}) , (?P<s>{NAME_TOKEN}) (?:weighs|is) "
     rf"(?P<p>{POLAR}) by {ANN_AMOUNT}",True),
    (rf"by {ANN_AMOUNT} , (?P<s>{NAME_TOKEN}) (?:weighs|is) "
     rf"(?P<p>{POLAR}) than (?P<o>{NAME_TOKEN})",False),
    (rf"(?P<s>{NAME_TOKEN}) (?:weighs|is) (?P<p>{POLAR}) than "
     rf"(?P<o>{NAME_TOKEN}) by {ANN_AMOUNT}",False),
    (rf"(?P<s>{NAME_TOKEN}) outweighs (?P<o>{NAME_TOKEN}) by {ANN_AMOUNT}",False),
)


def extract_composed(text):
    """Extract asserted relation and quantity, excluding mentions and fragments."""
    for pattern,reversed_order in RELATIONS:
        match=re.fullmatch(pattern+r" \.",text)
        if match and match["s"]!=match["o"]:
            mag=-1 if match.groupdict().get("p") in ("less","lighter") else 1
            sign=mag*(-1 if reversed_order else 1)
            left,right=(match["o"],match["s"]) if reversed_order else (match["s"],match["o"])
            mass=Q(int(match["mag"])*(1000 if match["unit"]=="kg" else 1))
            return left,right,sign,mass
    return None


def composed(text):
    relation=extract_composed(text)
    return relation[2] if relation else 0


def answer_composed(text, anchor, question):
    """One asserted relation plus one explicit grounded anchor/goal."""
    p=extract_composed(text)
    if p is None:
        return None
    a,b,sign,mag=p
    m=re.fullmatch(rf"(?P<id>{NAME_TOKEN}) weighs {ANN_AMOUNT} \.",anchor)
    q=re.fullmatch(rf"weight of (?P<id>{NAME_TOKEN}) in (?P<unit>g|kg) \?",question)
    if m is None or q is None or {m["id"],q["id"]}!={a,b}:
        return None
    first=int(m["id"]==b)
    known=Q(int(m["mag"])*(1000 if m["unit"]=="kg" else 1))
    from linear_goal import verify
    rows=[({first:1},known),({0:1,1:-1},sign*mag)]
    query={1-first:1}
    answer=solve(2,rows,query)
    if answer.status!="proved" or not verify(2,rows,query,answer) or answer.answer<0:
        return None
    return answer.answer/(1000 if q["unit"]=="kg" else 1)

def generated_composed(seed,form,word,unit):
    """Test helper for counterfactual surface forms, not used in training."""
    from random import Random
    rng=Random(seed)
    a,b=(f"item_{i}" for i in rng.sample(range(20000,30000),2))
    n=rng.randrange(1,60)
    anchor=Q(rng.randrange(70,136)*1000)
    amount=Q(n*(1000 if unit=="kg" else 1))
    swap=seed%2==0
    subject_sign=-1 if word in ("lighter","less") else 1
    if form=="tail":
        assertion=f"{a} weighs {word} than {b} by {n} {unit} ."
        sign=subject_sign
    elif form=="prefix":
        assertion=f"by {n} {unit} , {a} is {word} than {b} ."
        sign=subject_sign
    elif form=="reference":
        assertion=f"compared with {a} , {b} weighs {word} by {n} {unit} ."
        sign=-subject_sign
    elif form=="unconfirmed":
        assertion=f"{a} weighs {word} than {b} by {n} {unit} according to an unconfirmed note ."
        sign=0
    elif form=="not":
        assertion=f"compared with {a} , {b} is not {word} by {n} {unit} ."
        sign=0
    else:
        raise ValueError("unknown form")
    return Item(assertion,sign,anchor+(-1 if swap else 1)*sign*amount if sign else None,
                anchor,amount,swap)
