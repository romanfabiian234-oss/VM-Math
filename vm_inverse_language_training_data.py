"""Original training-only quantity-role stories; no access to the authored panel."""
from fractions import Fraction as Q
from random import Random


# Distinct source templates for model development vs calibration.
# Units are deliberately common; number magnitudes do not determine the roles.
NOUNS = ("items","pages","bottles","boxes","parts","labels","packets","cards")
TIMES = ("minutes","hours","seconds")

def _one(r,i,split):
    n=NOUNS[(i//3)%len(NOUNS)]; t=TIMES[(i//5)%len(TIMES)]; tick=t[:-1]
    style=i%4
    names=r.sample(("amber","maple","slate","copper","silver","cedar","stone","paper"),2)
    first,second=names
    a,b,c=r.sample(range(2,28),3)
    spans={"a":f"{a} {n}","b":f"{b} {n}","p":f"{a} {n} per {tick}","q":f"{b} {n} per {tick}",
           "u":f"{b} {t}","v":f"{c} {t}","w":f"{a} {t}"}
    variant=(i//4)%3
    switch=bool((i//12)%2)
    facts=[]
    def v(k):return spans[k]
    branch=i%3
    if branch==0:
        fam="rate_time"
        if variant==0:
            slots={"rate":v("p"),"time":v("u")}
            facts=[f"The {first} unit produces {v('p')}",f"Its actual run lasted {v('u')}",
                   f"The proposed booking of {v('v')} was unused"]
            question=f"How many {n} did the {first} unit produce"
            eq=f"{a}*{b}=x";answer=Q(a*b)
        elif variant==1:
            slots={"amount":v("a"),"time":v("u")}
            facts=[f"The confirmed batch contains {v('a')}",f"Working time was {v('u')}",
                   f"A separate trial lasted {v('v')}"]
            question=f"How many {n} per {tick} did the {first} unit produce"
            eq=f"x*{b}={a}";answer=Q(a,b)
        else:
            # rate from a, needed total from b. Third amount is a different sample.
            spans["c"]=f"{c} {n}"
            slots={"amount":v("b"),"rate":v("p")}
            facts=[f"The current order calls for {v('b')}",f"The active line puts out {v('p')}",
                   f"A canceled purchase listed {v('c')}"]
            question=f"How many {t} will the {first} line need"
            eq=f"{a}*x={b}";answer=Q(b,a)
    elif branch==1:
        fam="equal_output"
        # The same output is true independently of measurement order.
        slots={"rate":v("p"),"known_time":v("u"),"other_time":v("v")}
        facts=[f"The {first} line can turn out {v('p')}",
               f"The {first} line operated for {v('u')}",
               f"The {second} line operated for {v('v')}",
               f"The two lines completed the same number of {n}"]
        question=f"How many {n} per {tick} did the {second} line turn out"
        eq=f"x*{c}={a}*{b}";answer=Q(a*b,c)
    else:
        fam="parallel_rates"
        if variant%2:
            slots={"rate_a":v("p"),"rate_b":v("q"),"amount":f"{c} {n}"}
            facts=[f"The {first} station handles {v('p')}",f"The {second} station handles {v('q')}",
                   f"Both work at once to process {c} {n} total"]
            question=f"How many {t} will both stations need together"
            eq=f"x*({a}+{b})={c}";answer=Q(c,a+b)
        else:
            slots={"rate_a":v("p"),"rate_b":v("q"),"time":v("v")}
            facts=[f"The {first} station handles {v('p')}",f"The {second} station handles {v('q')}",
                   f"Both stations work simultaneously for {v('v')}"]
            question=f"How many {n} can both stations handle together"
            eq=f"x=({a}+{b})*{c}";answer=Q((a+b)*c)
    if style in (1,3) or switch:
        r.shuffle(facts)
    if split=="dev":
        dialogue=f"A shift summary follows. {'. '.join(facts)}. Request: {question}?"
    else:
        prefixes=("Review the job.","Look at the shift record.","From the station visit.","These details describe the work.")
        dialogue=f"{prefixes[style]} {'. '.join(facts)}. {question}?"
    return dict(id=f"inv-lang-{split}-{i:04}", parent=f"inv-lang-{split}-{i:04}",family=fam,
               text=dialogue,slots=slots,equation=eq,answer=str(answer),status="unique")


def cases(split):
    if split not in ("train","dev"):
        raise ValueError("only training/development rows may be generated here")
    r=Random(8459607 if split=="train" else 42919213)
    return [_one(r,i,split) for i in range(240 if split=="train" else 48)]


def negatives(split):
    """Controls with grammatically viable distractor equations, no real target equation."""
    if split not in ("train","dev"):
        raise ValueError("training/development only")
    r=Random(1483345 if split=="train" else 7483751)
    out=[]
    for j in range(72 if split=="train" else 18):
        u=NOUNS[j%len(NOUNS)]; plural=TIMES[j%len(TIMES)]; per=plural[:-1]
        a,b,c=r.sample(range(2,24),3)
        group=j%4
        if group==0:
            facts=[f"The conveyor usually handles {a} {u} per {per}",
                   f"The morning safety pause lasted {b} {plural}",
                   "No record gives the time it actually ran"]
            question=f"How many {u} did it really handle in operation"
        elif group==1:
            facts=[f"The stock count lists {a} {u}",
                   f"The delivery clerk was away for {b} {plural}",
                   "The work duration for this stock count was not recorded"]
            question=f"How many {u} per {per} did the count team check"
        elif group==2:
            facts=[f"One staging line lists {a} {u} per {per}",
                   f"The referral line lists {b} {u} per {per}",
                   f"A plan allowed {c} {plural} together, but neither actual run was logged"]
            question=f"How many {u} did the lines actually handle together"
        else:
            facts=[f"The first station runs at {a} {u} per {per}",
                   f"The first trial took {b} {plural}",
                   f"The second trial took {c} {plural}, but its output volume was not recorded"]
            question=f"How many {u} per {per} did the second station turn out"
        if j%3==0:r.shuffle(facts)
        t=". ".join(facts)+". "+question+"?"
        out.append(dict(id=f"inv-lang-unavailable-{split}-{j:03}",parent=f"inv-lang-unavailable-{split}-{j:03}",
                        family="control",text=t,roles=[],equation=None,answer=None,status="refused",
                        reason="missing_data_or_wrong_time_relation"))
    return out
