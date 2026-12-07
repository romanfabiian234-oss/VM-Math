"""Exact finite alternatives for a declared ambiguous transfer, not a guess."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from narrative_ground import NAME,VAL,UNITS,clean,decode,query,split_clauses

EITHER=rf"one of (?P<a>{NAME}) and (?P<b>{NAME}) gave {VAL} to the other"
REVIEW=rf"at review , (?P<who>{NAME}) held {VAL}"


@dataclass(frozen=True)
class Step:
    role:str
    a:str
    value:Q
    kind:str
    b:str|None=None


@dataclass(frozen=True)
class Possibility:
    status:str
    values:tuple=()
    visits:int=0
    peak_states:int=0


def compile_story(text,question):
    if len(text)>8000:
        return None
    target=query(question)
    if not target:
        return None
    who,(dim,scale)=target
    steps=[]
    for line in split_clauses(text):
        s=clean(line)
        m=re.fullmatch(EITHER,s)
        r=None if m else re.fullmatch(REVIEW,s)
        if m or r:
            obj=m or r
            kind,n=UNITS[obj["unit"]]
            z=Q(obj["amount"])*n
            if m and m["a"]==m["b"]:
                return None
            step=Step("either" if m else "observe",obj["a"] if m else obj["who"],z,kind,
                      obj["b"] if m else None)
        else:
            e=decode(s)
            if not e:
                return None
            if e.role=="ignore":
                continue
            step=Step(e.role,e.actor,e.amount,e.dimension,e.recipient)
        if step.kind!=dim or dim=="count" and step.value.denominator!=1:
            return None
        steps.append(step)
    return tuple(steps),who,scale


def calculate(steps,who,scale=1,*,cap=4096,greedy=False,project=False):
    if not 1<=cap<=8192 or len(steps)>128 or scale<=0:
        raise ValueError("inference bound")
    names=sorted({who,*(x.a for x in steps),*(x.b for x in steps if x.b is not None)})
    ix={n:i for i,n in enumerate(names)}
    ready=set()
    visits=0
    peak=1
    states={tuple(None for _ in names)}
    trim={}
    if project:
        last={}
        for at,e in enumerate(steps):
            for name in (e.a,e.b):
                if name is not None and name!=who:
                    last[name]=at
        for name,at in last.items():
            trim.setdefault(at,[]).append(ix[name])
    for at,e in enumerate(steps):
        if e.role not in ("anchor","add","sub","transfer","either","observe") or e.value<0:
            return Possibility("unsupported",visits=visits,peak_states=peak)
        a=ix[e.a]
        b=ix[e.b] if e.b is not None else None
        if e.role=="anchor":
            if a in ready:
                return Possibility("unsupported",visits=visits,peak_states=peak)
            ready.add(a)
        elif a not in ready or e.role in ("transfer","either") and (b not in ready or a==b):
            return Possibility("unsupported",visits=visits,peak_states=peak)
        nxt=set()
        for state in states:
            options=((a,b),(b,a)) if e.role=="either" else ((a,b),)
            if greedy:
                options=options[:1]
            for donor,recv in options:
                visits+=1
                w=list(state)
                if e.role=="anchor":
                    w[a]=e.value
                elif e.role=="observe":
                    if w[a]!=e.value:
                        continue
                elif e.role=="add":
                    w[a]+=e.value
                elif e.role=="sub":
                    w[a]-=e.value
                    if w[a]<0:
                        continue
                else:
                    w[donor]-=e.value
                    if w[donor]<0:
                        continue
                    w[recv]+=e.value
                for i in trim.get(at,()):
                    w[i]=None
                nxt.add(tuple(w))
                if len(nxt)>cap:
                    return Possibility("resource_bound",visits=visits,peak_states=cap)
        states=nxt
        peak=max(peak,len(states))
        if not states:
            return Possibility("inconsistent",visits=visits,peak_states=peak)
    if ix[who] not in ready:
        return Possibility("unsupported",visits=visits,peak_states=peak)
    vals=tuple(sorted({s[ix[who]]/scale for s in states}))
    return Possibility("proved" if len(vals)==1 else "ambiguous",vals,visits,peak)


def run(text,question):
    a=compile_story(text,question)
    return calculate(*a) if a else Possibility("unsupported")


def factored(steps,who,scale=1,*,cap=4096,project=True):
    """Validate closed independent groups; preserve conflicts outside the target."""
    if not 1<=cap<=8192 or len(steps)>128:
        raise ValueError("inference bound")
    people=sorted({who,*(x.a for x in steps),*(x.b for x in steps if x.b is not None)})
    group={a:a for a in people}
    ready=set()
    for e in steps:
        if e.role=="anchor":
            if e.a in ready:
                return Possibility("unsupported")
            ready.add(e.a)
        elif e.a not in ready or e.role in ("transfer","either") and (
                e.b not in ready or e.a==e.b):
            return Possibility("unsupported")
        if e.b is not None:
            a,b=group[e.a],group[e.b]
            group={person:(min(a,b) if tag in (a,b) else tag)
                   for person,tag in group.items()}
    if who not in ready:
        return Possibility("unsupported")
    parts={}
    for e in steps:
        parts.setdefault(group[e.a],[]).append(e)
    visits,peak=0,0
    overall=None
    unknown=False
    for tag,block in parts.items():
        target=who if tag==group[who] else block[0].a
        z=calculate(block,target,scale,cap=cap,project=project)
        visits+=z.visits
        peak=max(peak,z.peak_states)
        if z.status in ("inconsistent","unsupported"):
            return Possibility(z.status,visits=visits,peak_states=peak)
        if z.status=="resource_bound":
            unknown=True
        if target==who:
            overall=z
    if unknown:
        return Possibility("resource_bound",visits=visits,peak_states=peak)
    return Possibility(overall.status,overall.values,visits,peak)
