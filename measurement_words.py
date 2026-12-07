"""Bounded English fraction adapter for exact measurement conversion."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import resource
import time
from expression_eval import Unsupported
from measurement_exact import FORMS, extract, panel

SMALL={w:i for i,w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS={w:i*10 for i,w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(),2)}
DEN={w:d for d,w in enumerate("half third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(),2)}
DEN["quarter"]=4
PLURAL={w+"s":n for w,n in DEN.items() if w!="half"}
PLURAL["halves"]=2


def chunk(xs):
    if not xs:
        raise Unsupported("integer_words")
    if len(xs)==1 and xs[0] in SMALL|TENS:
        return (SMALL|TENS)[xs[0]]
    if len(xs)==2 and xs[0] in TENS and xs[1] in SMALL and 1<=SMALL[xs[1]]<=9:
        return TENS[xs[0]]+SMALL[xs[1]]
    if len(xs)>=2 and xs[0] in SMALL and 1<=SMALL[xs[0]]<=9 and xs[1]=="hundred":
        tail=xs[2:]
        if tail and tail[0]=="and":
            tail=tail[1:]
            if not tail:raise Unsupported("integer_words")
        if "hundred" not in tail and "and" not in tail:
            return 100*SMALL[xs[0]]+(chunk(tail) if tail else 0)
    raise Unsupported("integer_words")


def integer(xs):
    if xs.count("thousand")==1:
        i=xs.index("thousand")
        a=chunk(xs[:i])
        tail=xs[i+1:]
        if tail and tail[0]=="and":
            tail=tail[1:]
            if not tail:raise Unsupported("integer_words")
        if not a:raise Unsupported("integer_words")
        return a*1000+(chunk(tail) if tail else 0)
    return chunk(xs)


def fraction(text):
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){1,12}",text):
        raise Unsupported("fraction_words")
    w=re.split(r"[- ]",text)
    if w[:-1]==["a"]:
        n=1
    else:
        n=integer(w[:-1])
    den=(DEN if n==1 else PLURAL).get(w[-1])
    if n<=0 or den is None:
        raise Unsupported("fraction_agreement")
    return Q(n,den)


def solve(text,words):
    try:
        value,a,b,_=extract(text)
    except Unsupported as e:
        if not words or str(e)!="amount_form":
            raise
        for rex in FORMS:
            item=rex.fullmatch(text)
            if item:
                src=item["src"]
                m=re.fullmatch(r"([a-z -]{2,100}) of a ([a-z]+)",src)
                if not m:raise Unsupported("fraction_envelope")
                q=fraction(m[1])
                l,r=item.span("src")
                patched=text[:l]+f"{q.numerator}/{q.denominator} of a {m[2]}"+text[r:]
                value,a,b,_=extract(patched)
                break
        else:raise Unsupported("question_form")
    y=value*a/b
    if y*b/a!=value:raise RuntimeError("roundtrip certificate")
    return y


def run():
    started=time.process_time()
    sets={}
    for seed in (62513,96171):
        rows,digest=panel(seed,240,False)
        arms={k:Counter(total=len(rows)) for k in ("digits","digits_and_words")}
        for q,g in rows:
            for name,c in arms.items():
                try:
                    p=solve(q,name=="digits_and_words")
                    c["right" if p==Q(g) else "wrong"]+=1
                except (Unsupported,ArithmeticError,ValueError) as err:
                    c["refused"]+=1
                    c[str(err) if isinstance(err,Unsupported) else type(err).__name__]+=1
        sets[seed]={"sha256":digest,"counts":arms}
    invalid=("one thirds","two half","one and two thirds","zero quarters","two-thirds or half","ten thousand and fifths")
    accepted=0
    for bad in invalid:
        try:fraction(bad)
        except Unsupported:continue
        accepted+=1
    return {"panels":sets,"invalid_fraction_tests":len(invalid),"invalid_accepted":accepted,
            "cpu_s":time.process_time()-started,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),sort_keys=True,indent=2)+"\n")
