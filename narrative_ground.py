"""Small from-scratch grounding controls for original ledger narratives."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import re

# Units produce base cents, grams and item counts. No implicit exchange rate.
UNITS={"cent":("money",1),"cents":("money",1),"dollar":("money",100),
       "dollars":("money",100),"gram":("mass",1),"grams":("mass",1),
       "kilogram":("mass",1000),"kilograms":("mass",1000),
       "box":("count",1),"boxes":("count",1)}
LABELS=("anchor","add","sub","ignore","unknown")
NAME=r"[a-z][a-z]{2,15}"
AMOUNT=r"[0-9]{1,7}(?:/[1-9][0-9]{0,6}|\.[0-9]{1,5})?"
UNIT="(?:"+"|".join(UNITS)+")"
VAL=rf"(?P<amount>{AMOUNT}) (?P<unit>{UNIT})"
CLAUSES=(
 (rf"(?P<subject>{NAME}) started with {VAL}", "anchor"),
 (rf"(?P<subject>{NAME}) initially held {VAL}", "anchor"),
 (rf"at opening , (?P<subject>{NAME}) had {VAL}", "anchor"),
 (rf"{VAL} belonged to (?P<subject>{NAME}) at the start", "anchor"),
 (rf"(?P<subject>{NAME}) received {VAL}", "add"),
 (rf"(?P<subject>{NAME}) paid {VAL}", "sub"),
 (rf"(?P<subject>{NAME}) set aside {VAL}", "sub"),
 (rf"(?P<subject>{NAME}) removed {VAL}", "sub"),
 (rf"(?P<subject>{NAME}) added {VAL}", "add"),
 (rf"{VAL} was added to (?P<subject>{NAME})", "add"),
 (rf"(?P<subject>{NAME}) gave (?P<other>{NAME}) {VAL}", "transfer"),
 (rf"{VAL} went from (?P<subject>{NAME}) to (?P<other>{NAME})", "transfer"),
 (rf"(?P<other>{NAME}) got {VAL} from (?P<subject>{NAME})", "transfer"),
 (rf"the rejected report assigned {VAL} to (?P<subject>{NAME})", "ignore"),
 (rf"the plan to charge (?P<subject>{NAME}) {VAL} was canceled", "ignore"),
)


@dataclass(frozen=True)
class Source:
    role:str
    quantity:Q|None
    dimension:str|None
    entity:str|None
    amount_span:tuple|None=None


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"([,;:!?]|(?<![0-9])\.|\.(?![0-9]))",
                                         r" \1 ",text.lower())).strip()


def split_clauses(text):
    # Decimal dots inside digits are not sentence terminators.
    return tuple(x.strip() for x in re.split(r"(?<![0-9])\.|\.(?![0-9])",text) if x.strip())


def query(text):
    q=re.fullmatch(rf"(?:what is|state) the final amount for (?P<who>{NAME}) in (?P<unit>{UNIT}) \?",clean(text))
    if not q:
        return None
    return q["who"],UNITS[q["unit"]]


@dataclass(frozen=True)
class Entry:
    role:str
    amount:Q
    dimension:str
    actor:str
    recipient:str|None
    span:tuple


def decode(text):
    s=clean(text)
    for pat,role in CLAUSES:
        m=re.fullmatch(pat,s)
        if not m:
            continue
        known=m["subject"]
        other=m.groupdict().get("other")
        if known==other:
            return None
        dim,scale=UNITS[m["unit"]]
        return Entry(role,Q(m["amount"])*scale,dim,known,other,m.span("amount"))
    return None


def source(text,who):
    event=decode(text)
    if event is None:
        return Source("unknown",None,None,None)
    role,entity,other=event.role,event.actor,event.recipient
    if role=="transfer":
        role="sub" if who==entity else "add" if who==other else "ignore"
    if who not in (entity,other) or role=="ignore":
        return Source("ignore",None,None,entity)
    return Source(role,event.amount,event.dimension,who,event.span)


def ledger(sources,dim,scale):
    initial=None
    ans=Q(0)
    for s in sources:
        if s.role=="ignore":
            continue
        if s.role not in ("anchor","add","sub") or s.dimension!=dim:
            return None
        if dim=="count" and s.quantity.denominator!=1:
            return None
        if s.role=="anchor":
            if initial is not None:
                return None
            initial=s.quantity
            ans=initial
        elif initial is None:
            return None
        elif s.role=="add":
            ans+=s.quantity
        else:
            ans-=s.quantity
        if ans<0:
            return None
    return ans/scale if initial is not None else None


def strict(text,question):
    t=query(question)
    if not t or len(text)>2000:
        return None
    who,(dim,scale)=t
    return ledger((source(x,who) for x in split_clauses(text)),dim,scale)


def lexical_features(clause,who,*,role_tokens=False,train_entities=()):
    tokens=clean(clause).split()
    x=[]
    for t in tokens:
        if t==who:
            x.append("@Q")
        elif re.fullmatch(AMOUNT,t):
            x.append("@N")
        elif t in UNITS:
            x.append("@U")
        elif t in train_entities:
            x.append("@O")
        else:
            x.append(t)
    items=[f"w:{t}" for t in x]
    if role_tokens:
        items.extend(f"p{k}:{t}" for k,t in enumerate(x))
        items.extend(f"b:{a}/{b}" for a,b in zip(x,x[1:]))
    return Counter(["bias",*items])


def learn(clauses,seed,*,structure=False):
    import numpy as np
    names=tuple(sorted({w for pkt,w,l in clauses}))
    blocks=[lexical_features(pkt,w,role_tokens=structure,train_entities=names) for pkt,w,l in clauses]
    words=tuple(sorted(set(k for row in blocks for k in row)))
    x=np.asarray([[r[k] for k in words] for r in blocks],float)
    y=np.eye(len(LABELS))[[LABELS.index(l) for pkt,w,l in clauses]]
    w=np.random.default_rng(seed).normal(0,.018,(len(words),len(LABELS)))
    for _ in range(130):
        z=x@w
        e=np.exp(z-z.max(axis=1,keepdims=True))
        w-=.5*(x.T@(e/e.sum(axis=1,keepdims=True)-y)/len(x)+.005*w)
    return {"structure":structure,"train_entities":names,"weights":dict(zip(words,w.tolist()))}


def learned_prob(clause,who,m):
    import numpy as np
    features=lexical_features(clause,who,role_tokens=m["structure"],
                              train_entities=m.get("train_entities",()))
    # Explicit vector: softmax outputs are scores, not verified semantics.
    z=np.array([sum(m["weights"][k][j]*c for k,c in features.items() if k in m["weights"])
                for j in range(len(LABELS))])
    ez=np.exp(z-max(z))
    idx=int(np.argmax(ez))
    return LABELS[idx],float(ez[idx]/sum(ez))


def learned_source(clause,who,model,threshold=0.):
    role,conf=learned_prob(clause,who,model)
    if conf<threshold:
        return Source("unknown",None,None,None)
    if role in ("ignore","unknown"):
        return Source(role,None,None,None)
    s=clean(clause)
    xs=list(re.finditer(VAL,s))
    if len(xs)!=1:
        return Source("unknown",None,None,None)
    m=xs[0]
    dim,scale=UNITS[m["unit"]]
    return Source(role,Q(m["amount"])*scale,dim,who,m.span("amount"))


def learned_story(text,question,model,threshold):
    t=query(question)
    if not t:
        return None
    who,(dim,scale)=t
    return ledger((learned_source(x,who,model,threshold) for x in split_clauses(text)),
                  dim,scale)
