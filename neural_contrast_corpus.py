"""Original paired questions for learning roles rather than answer priors."""
import hashlib
from fractions import Fraction as Q
import re
from collections import Counter
import numpy as np

from learned_gsm_baseline import Q as QUESTION,UNK,tokens
from learned_trace_planner import MENTIONS


def unseen_group(trace):
    key="/".join(str(o)+str(int(any(s>=MENTIONS for s in l)))+str(int(any(s>=MENTIONS for s in r)))
                 for o,l,r in trace)
    return hashlib.sha256(key.encode()).digest()[0]%5==0


def reorder(t):
    if len(t)!=3:
        return t
    op,l,r=t[2]
    shift=lambda s:tuple(MENTIONS+1-(j-MENTIONS) if MENTIONS<=j<=MENTIONS+1 else j for j in s)
    return [t[1],t[0],(op,shift(l),shift(r))]


def pairs(vocab,count,training,seed,*,records=None,held_templates=None,held_names=None,varied=False):
    if held_templates is None:
        held_templates=not training
    if held_names is None:
        held_names=not training
    known={w:i for i,w in enumerate(vocab)}
    old=("mike","jake","sarah","maria","john","anna")
    if varied:
        if not training or held_names or held_templates:
            raise ValueError("varied wording is only a training arm")
        old+=("josh","peter","david","bob","alex","ben","jane","tom","mark","jim","susan","rose")
    fresh=("emma","paul","james","lisa","jenny","jack")
    bank=tuple(w for w in (fresh if held_names else old) if w in known)
    if len(bank)<2:
        raise ValueError("too few identifiers in published vocabulary")
    r=np.random.default_rng(seed)
    out=[]
    audit=Counter()
    for z in range(30*count):
        left,right=r.choice(bank,size=2,replace=False)
        init=[int(i) for i in r.choice(np.arange(18,99),size=2,replace=False)]
        extras=[int(i) for i in r.choice(np.arange(2,17),size=2,replace=False)]
        noise=int(r.integers(100,160))
        pre=bool(r.integers(2))
        dist=bool(r.integers(2))
        oa,ob=(int(x) for x in r.integers(0,3,2))
        family=z%4
        unit=("tickets","cards","books","coins","apples","pencils")[z%6] if varied else "tickets"
        def phrase(n,p,q,o):
            if varied:
                style=(z//4)%4
                intro=(f"{n} started with {p} {unit}.",f"there were {p} {unit} for {n}.",
                       f"{n} counted {p} {unit}.",f"at the start {n} held {p} {unit}.")[style]
                add=(f"{n} got {q} additional {unit}.",f"{q} more were added to the supply for {n}.",
                     f"the next day {n} received {q} of them.",f"later {n} had an increase of {q}.")[style]
                sub=(f"{n} lost {q} of them.",f"{q} were taken from the supply of {n}.",
                     f"the next day {n} gave away {q} of them.",f"later {n} had a decrease of {q}.")[style]
                mul=(f"{n} finished with {q} times as many.",f"this amount for {n} was increased by a factor of {q}.",
                     f"the next day the total for {n} was {q} times the original total.",
                     f"later the quantity for {n} became {q} times as large.")[style]
                return intro+" "+(add,sub,mul)[o]
            if not held_templates:
                intro=(f"{n} began with {p} tickets",f"{n} initially had {p} tickets")[pre]
                act=(f" found {q} more",f" used {q} tickets",f" multiplied that count by {q}")[o]
                return intro+" and"+act+"."
            intro=f"at first {p} tickets belonged to {n}."
            act=(f" another {q} went to {n}",f" of those {q} were removed from {n}",f" {q} times that count is what {n} ended with")[o]
            return intro+act+"."
        ids={"p0":init[0],"p1":init[1],"q0":extras[0],"q1":extras[1],"noise":noise}
        a=phrase(left,ids["p0"],ids["q0"],oa)
        b=phrase(right,ids["p1"],ids["q1"],ob)
        narrative=((a+" "+b) if pre else (b+" "+a))
        if dist:
            narrative=(f"ticket number {noise} is only an identifier. "+narrative if pre
                       else narrative+f" ticket number {noise} is just an identifier.")
        matches=list(re.finditer(r"\d+",narrative))
        ref={int(m.group()):i for i,m in enumerate(matches)}
        va,vb=(Q(init[i])+extras[i] if o==0 else Q(init[i])-extras[i] if o==1
               else Q(init[i])*extras[i] for i,o in enumerate((oa,ob)))
        def first(i,o):
            return o,(ref[init[i]],),(ref[extras[i]],)
        programs=[]
        for flipped,(x,y) in enumerate(((left,right),(right,left))):
            if family in (0,1):
                t=[first(flipped,(oa,ob)[flipped])]
                question=(f" how many tickets does {x} have now?" if not held_templates else
                          f" what is the final number of tickets for {x}?")
                expected=(va,vb)[flipped]
            elif family==2:
                t=[first(0,oa),first(1,ob),(1,(MENTIONS+flipped,),(MENTIONS+1-flipped,))]
                question=(f" subtract {y}'s final count from {x}'s final count." if not held_templates else
                          f" from the final count for {x}, take away the final count for {y}.")
                expected=(va-vb,vb-va)[flipped]
            else:
                t=[first(0,oa),first(1,ob),(1,(MENTIONS+1-flipped,),(MENTIONS+flipped,))]
                question=(f" what remains if {x}'s final count is taken away from {y}'s final count?" if not held_templates
                          else f" remove the final amount for {x} from the final amount for {y}.")
                expected=(vb-va,va-vb)[flipped]
            if varied:
                style=(z//4)%3
                if family in (0,1):
                    ask=(f" how many {unit} are left for {x}?",f" find the total quantity for {x} at the end.",
                         f" how large is the supply belonging to {x} today?")
                else:
                    a,b=(x,y) if family==2 else (y,x)
                    ask=(f" what is the signed difference from the final total of {a} to that of {b}, taking {a} first?",
                         f" what is the amount for {a} minus the amount for {b} after both changes?",
                         f" starting from the new total of {a}, remove the new total of {b}.")
                question=ask[style]
            if len(t)==3 and not pre:
                t=reorder(t)
            if training and (unseen_group(t) or unseen_group(reorder(t))):
                break
            # Role text and positions, never operation IDs or entity indices as inputs.
            text=narrative+question
            u=[QUESTION,*[known.get(w,UNK) for w in tokens(text)]]
            idx=[1+len(tokens(text[:m.start()])) for m in matches]
            assert all(0<=i<len(u) for i in idx)
            programs.append(((u,idx,t),expected,text))
        if len(programs)!=2 or programs[0][1]==programs[1][1]:
            continue
        out.append((programs[0][0],programs[1][0]))
        if records is not None:
            records.extend(dict(question=text,answer=f"#### {expected}")
                           for _,expected,text in programs)
        audit[f"family_{family}"]+=1
        audit["distractor"]+=int(dist)
        if len(out)==count:
            return out,audit
    raise RuntimeError("could not generate suitably disjoint pairs")


if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    from learned_gsm_baseline import read,vocabulary
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    a=p.parse_args()
    v,_=vocabulary(read(a.data,"train"))
    print(json.dumps({k:pairs(v,240,t,s)[1] for k,t,s in
                      (("fit",True,4017),("held",False,605733))},indent=2))
