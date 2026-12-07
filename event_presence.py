"""Exact finite worlds for explicitly affirmed, denied and unresolved events."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from narrative_ambiguity import REVIEW,Possibility,Step
from narrative_ground import UNITS,clean,decode,query,split_clauses

MODES={
    "confirmed":r"it was confirmed that (?P<body>.+)",
    "denied":r"it was established that the following did not happen : (?P<body>.+)",
    "uncertain":r"it is not known whether (?P<body>.+)",
}
K_OF=r"exactly (?P<count>[0-9]{1,2}) of the unresolved occurrences happened"


@dataclass(frozen=True)
class Flagged:
    step:Step
    mode:str="confirmed"


def compile_case(text,question):
    if len(text)>7000:
        return None
    t=query(question)
    if not t:
        return None
    who,(dim,scale)=t
    events=[]
    total=None
    for line in split_clauses(text):
        clause=clean(line)
        last=re.fullmatch(K_OF,clause)
        if total is not None:
            return None
        if last:
            total=int(last["count"])
            continue
        if z:=re.fullmatch(REVIEW,clause):
            kind,k=UNITS[z["unit"]]
            x=Step("observe",z["who"],Q(z["amount"])*k,kind)
            mode="confirmed"
        else:
            mode="confirmed"
            for k,p in MODES.items():
                if m:=re.fullmatch(p,clause):
                    mode=k
                    clause=m["body"]
                    break
            src=decode(clause)
            if src is None:
                return None
            if src.role=="ignore":
                if mode!="confirmed":
                    return None
                continue
            if mode!="confirmed" and src.role=="anchor":
                return None
            x=Step(src.role,src.actor,src.amount,src.dimension,src.recipient)
        if x.kind!=dim or dim=="count" and x.value.denominator!=1:
            return None
        events.append(Flagged(x,mode))
    return tuple(events),who,scale,total


def possible(events,who,scale=1,exact_count=None,*,cap=4096,policy="all",project=True):
    if not 1<=cap<=8192 or len(events)>128 or policy not in ("all","happened","ignored"):
        raise ValueError("finite work contract")
    actors=sorted({who,*(e.step.a for e in events),*
                   (e.step.b for e in events if e.step.b is not None)})
    index={a:i for i,a in enumerate(actors)}
    defined=set()
    expiry={}
    work=0
    if project:
        t={}
        for j,event in enumerate(events):
            if event.mode=="denied":
                continue
            for act in (event.step.a,event.step.b):
                if act is not None and act!=who:
                    t[act]=j
        for act,j in t.items():
            expiry.setdefault(j,[]).append(index[act])
    rem=sum(x.mode=="uncertain" for x in events)
    bank={(tuple(None for _ in actors),0)}
    peak=1
    for j,event in enumerate(events):
        if event.mode=="denied":
            continue
        e=event.step
        a=index[e.a]
        b=index[e.b] if e.b is not None else None
        unsure=event.mode=="uncertain"
        if unsure:
            rem-=1
        if e.role=="anchor":
            if a in defined or unsure:
                return Possibility("unsupported",visits=work,peak_states=peak)
            defined.add(a)
        elif a not in defined or e.role=="transfer" and (b not in defined or a==b):
            return Possibility("unsupported",visits=work,peak_states=peak)
        if unsure:
            directions=(False,True) if policy=="all" else (policy=="happened",)
        else:
            directions=(True,)
        nxt=set()
        for state,occ in bank:
            for did in directions:
                work+=1
                count=occ+int(did and unsure) if exact_count is not None else 0
                if exact_count is not None and not count<=exact_count<=count+rem:
                    continue
                row=list(state)
                if did:
                    if e.role=="anchor":
                        row[a]=e.value
                    elif e.role=="observe":
                        if row[a]!=e.value:
                            continue
                    elif e.role=="add":
                        row[a]+=e.value
                    elif e.role in ("sub","transfer"):
                        row[a]-=e.value
                        if row[a]<0:
                            continue
                        if e.role=="transfer":
                            row[b]+=e.value
                    else:
                        return Possibility("unsupported",visits=work,peak_states=peak)
                for i in expiry.get(j,()):
                    row[i]=None
                nxt.add((tuple(row),count))
                if len(nxt)>cap:
                    return Possibility("resource_bound",visits=work,peak_states=cap)
        bank=nxt
        peak=max(peak,len(bank))
        if not bank:
            return Possibility("inconsistent",visits=work,peak_states=peak)
    if index[who] not in defined:
        return Possibility("unsupported",visits=work,peak_states=peak)
    vals=tuple(sorted({state[index[who]]/scale for state,k in bank
                       if exact_count is None or k==exact_count}))
    return Possibility(("inconsistent" if not vals else "proved" if len(vals)==1 else "ambiguous"),
                       vals,work,peak)
