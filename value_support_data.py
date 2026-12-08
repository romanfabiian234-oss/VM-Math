"""Original same-value role-span counterfactuals; no external fitting data."""
from dataclasses import dataclass
from random import Random
import re

from train_value_word_binder import TRAIN_NAMES,HOLD_NAMES

# Entire wording/event groups are held together. Development uses fitted
# wording but new stories and a separate namespace; transfer uses a new renderer.
SCOPES = (
    ("north", "south", "east", "west", "upper", "lower"),
    ("early", "late", "spring", "autumn", "morning", "evening"),
    ("indoor", "outdoor", "public", "private", "main", "side"),
)
WORDS = (
    "at stall ledger sheet record receipt count items units of total paid had "
    "each cost priced for the sale which how many sold in according to from "
    "line notes show charged per accounted for copies together generated takings "
    "ticket version moved logged listed cleared as sales added up report "
    "bid register then subtotal mark respectively fetched says check purchase "
    "came labels points published dated fold folio verified numbers not cannot derive "
    "no amount was entered withheld correction different inconsistent item entry"
)
PUNCT = (".", ",", ";", ":", "?", "-", "'", "(", ")", "/")

@dataclass(frozen=True)
class Rect:
    text: str
    names: tuple
    rows: tuple
    gold: tuple | None
    values: tuple | None
    answer: tuple | None
    family: str
    pair: str


def vocabulary():
    from value_word_binder import SPECIAL
    all_words = sorted(set(WORDS.split()) | set(PUNCT) | set(sum(SCOPES, ())))
    return {w:i for i,w in enumerate((*SPECIAL,*all_words))}


def block(style, scope, a, b, c, p, q, r, missing=False):
    tag = dict(C=str(c), X=f"{p} cents", Y=f"{q} cents", R=f"{r} cents")
    f = {
        0:f"Ledger {scope}: {a} cost @X each and {b} cost @Y each. Count @C units; receipt @R.",
        1:f"At the {scope} stall @C items sold. The receipt was @R, with {b} at @Y per item and {a} at @X per item.",
        2:f"The {scope} sale notes show {b} charged @Y each. Receipt @R for @C units. The price of {a} was @X each.",
        3:f"At stall {scope}, the takings came to @R. For {a} and {b} the labels read @X and @Y respectively. The register cleared @C items.",
        4:f"Filed under {scope} is an entry: @X per {a}, a subtotal of @R, @Y per {b}, and @C copies together.",
    }[style]
    parts=[];keys={};j=0
    for m in re.finditer(r"@[CXYR]",f):
        parts.append(f[j:m.start()]);k=m[0][1]
        t=tag[k] if not (missing and k=="R") else "amount withheld"
        n=sum(map(len,parts));parts.append(t)
        if t==tag[k]:keys[k]=(n,n+len(t))
        j=m.end()
    return "".join(parts)+f[j:],keys


def sample(seed, i, family):
    """Return two inverse goals per valid story, plus a paired missing/invalid case."""
    r=Random(seed*7649+i*102521+{'train':11111,'dev':12121,'structure':31337,'cue':41513}[family])
    names=tuple(r.sample(TRAIN_NAMES if family=="train" else HOLD_NAMES,2))
    a,b=names; offsets=dict(train=0,dev=6,structure=12,cue=18)
    lo=2+offsets[family]+i%6
    x,y=r.randrange(lo,lo+5),r.randrange(lo,lo+5)
    c=x+y;p,q=r.sample(range(4+offsets[family],42+offsets[family]),2);rr=p*x+q*y
    pool=SCOPES[2 if family=="cue" else (i%2)]; scopes=r.sample(pool,2)
    styles=(3,4) if family=="structure" else (0,1,2)
    foreground=r.choice(styles)
    background=r.choice(styles)
    docs=[block(style,sc,a,b,c,p,q,rr)
          for style,sc in zip((foreground,background),scopes)]
    def make(docs, t, case):
        order=(0,1) if (i+seed)%2 else (1,0);parts=[];spans={}
        for j in order:
            if parts:parts.append(" ")
            n=sum(map(len,parts));s,k=docs[j];parts.append(s)
            spans[j]={z:(n+u,n+v) for z,(u,v) in k.items()}
        con=(" How many "+a+" and "+b+" sold in the "+scopes[t]+" sale?")
        if family=="structure":
            con=" According to the "+scopes[t]+" report, how many of "+a+" and "+b+" moved?"
        parts.append(con)
        # Full lattice carried as origin offsets only; every role occurrence
        # can be independently flipped even when numeric answers are identical.
        import itertools
        rows=[]
        for flip in itertools.product((0,1),repeat=4):
            if all(k in spans[u] for k,u in zip("CXYR",flip)):
                rows.append(tuple(spans[u][k] for k,u in zip("CXYR",flip)))
        pr=Random(seed+i*893+53);pr.shuffle(rows)
        g=tuple(spans[t][k] for k in "CXYR") if case=="valid" else None
        return Rect("".join(parts),names,tuple(rows),g,(c,p,q,rr) if g else None,
                    (x,y) if g else None,family,f"{family}-{seed}-{i}")
    out=[make(docs,t,"valid") for t in (0,1)]
    # Missing targeted receipt with the same value still present in the other
    # source. Both target positions are used; alternate the controlled family.
    t=(i//2+seed)%2; docs[t]=block((foreground,background)[t],scopes[t],a,b,c,p,q,rr,missing=True)
    out.append(make(docs,t,"missing"))
    return out
