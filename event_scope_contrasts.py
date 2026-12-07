"""Unchanged numbers but changed query, unit or scope, against direct algebra."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from random import Random
import resource
from time import perf_counter
from event_presence_interface import run as solve


def encoded(amount,u):
    return str(amount)+" "+u


def independent(anchor,events,who,total):
    allowed=tuple(i for i,a in enumerate(events) if a[0]=="unknown")
    out=set()
    for z in product((0,1),repeat=len(allowed)):
        f=dict(zip(allowed,z))
        amounts=dict(anchor)
        gross=sum(e[3] for i,e in enumerate(events) if f.get(i,0))
        if gross!=total:
            continue
        for i,(tag,s,t,q) in enumerate(events):
            if tag=="fact" or f.get(i,0):
                amounts[s]-=q
                amounts[t]+=q
                if amounts[s]<0:
                    break
        else:
            out.add(amounts[who])
    return [str(v) for v in sorted(out)]


def check():
    c=Counter()
    start=perf_counter()
    for seed in range(15200,15440):
        d=Random(seed)
        a,b,c1=d.sample(("tova","mira","ellis","nadia"),3)
        anchor={n:Q(d.randrange(10,36)) for n in (a,b,c1)}
        al=[f"{n} started with {v} grams" for n,v in anchor.items()]
        events=[
            ("fact",a,b,Q(d.randrange(1,9))),
            ("unknown",a,c1,Q(d.randrange(2,6),2)),
            ("denied",b,c1,Q(d.randrange(1,9))),
            ("unknown",b,a,Q(d.randrange(1,11),2)),
        ]
        phrasing={"fact":"It was confirmed that ","unknown":"It is not known whether ",
                  "denied":"It was established that the following did not happen: "}
        prompts=[phrasing[flag]+f"{src} gave {dst} {encoded(weight,'grams')}"
                 for flag,src,dst,weight in events]
        actual=events[1][3] if seed%2 else events[3][3]
        small=seed%4==0
        measured=encoded(actual/1000,"kilograms") if small else encoded(actual,"grams")
        sent=f"The total amount moved by unresolved occurrences was {measured}"
        text=". ".join(al+prompts+[sent])+"."
        for ans in (a,b,c1):
            q=f"What is the final amount for {ans} in grams?"
            expected=independent(anchor,events,ans,actual)
            z=solve(text,q,"presence")
            assert z["possible"]==expected
            assert z["status"]==("inconsistent" if not expected else
                                 "proved" if len(expected)==1 else "ambiguous")
            c["asserted_scope_checked"]+=1
            old=solve(text.replace("by unresolved occurrences","by all events"),q,"presence")
            assert old["status"]=="unsupported"
            c["unmatched_scope_refused"]+=1
        # Same number but unknown/unrecognized unit cannot be ignored.
        malformed=text.replace(measured,measured.rsplit(" ",1)[0]+" boxes")
        got=solve(malformed,f"What is the final amount for {a} in grams?","presence")
        assert got["status"]=="unsupported"
        c["mismatched_unit_refused"]+=1
    return {"counts":c,"wall_s":perf_counter()-start,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
