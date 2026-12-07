"""Learn whether an already identified event is asserted, keeping boundary cues."""
from collections import Counter
from random import Random
from transfer_factor import logistic,activation

# Event span is marked separately from the numerical model to isolate scope.
TRAIN=(
 ("confirmed that {e} .",1),("the report did not confirm that {e} .",0),
 ("the notice says {e} did occur .",1),("the plan says {e} did not occur .",0),
 ("no receipt was filed ; {e} did occur .",1),
 ("a receipt was filed ; {e} did not occur .",0),
 ("proposed {e} but it was canceled .",0),
 ("previous plans were canceled ; {e} occurred .",1),
)
TEST={
 "negation-left":("an auditor could not confirm that {e} .",0),
 "negation-right":("the log says {e} never actually occurred .",0),
 "false-negative-trap":("the archive did not keep a note ; {e} occurred .",1),
 "qualified-new":("the rumor says {e} without confirmation .",0),
 "positive-in-body":("the log confirms {e} although no receipt was saved .",1),
 "polarity-contrast":("a reviewer declined a receipt ; {e} did not occur .",0),
 "deny-and-then":("a supplier once denied the plan ; {e} did occur .",1),
 "quote-after":("the statement {e} was retracted as inaccurate .",0),
}


def make(seed,kind):
    r=Random(seed)
    people=("lena","mikk","joan","pat","tori","dari","clara","ivan")
    a,b=r.sample(people,2)
    event=f"{a} sent {b} {r.randrange(1,90)} grams"
    t,y=kind
    text=t.format(e=event)
    i=text.index(event)
    return text,(i,i+len(event)),y


def feature(row,*,boundary=False):
    text,(l,r),label=row
    before=text[:l].strip().split()
    after=text[r:].strip().split()
    out=Counter(["bias"])
    if not boundary:
        out.update("w:"+x for x in before+after)
        return out
    # A boundary separates unrelated remarks from the actual assertion.
    before=before[len(before)-before[::-1].index(";"):] if ";" in before else before
    after=after[:after.index("although")] if "although" in after else after
    out.update("l:"+x for x in before)
    out.update("r:"+x for x in after)
    return out


def learn(rows,seed,boundary):
    return logistic([(feature(x,boundary=boundary),x[2]) for x in rows],seed)


def predict(row,w,boundary):
    return int(activation(w,feature(row,boundary=boundary))>=0)
