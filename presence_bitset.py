"""Preserve exact cardinality alternatives as bitsets on complete balance states."""
from event_presence import Possibility


def packed(events,who,scale=1,exact_count=None,*,cap=4096,relaxed=None):
    if not 1<=cap<=8192 or len(events)>128 or scale<=0:
        raise ValueError("bounded packed experiment")
    if exact_count is not None and relaxed is not None:
        raise ValueError("only one count condition")
    actors=sorted({who,*(e.step.a for e in events),*(e.step.b for e in events if e.step.b)})
    ix={a:i for i,a in enumerate(actors)}
    target=ix[who]
    ready=set()
    last={}
    for j,e in enumerate(events):
        for a in (e.step.a,e.step.b):
            if e.mode!="denied" and a is not None and a!=who:
                last[a]=j
    expire={}
    for a,j in last.items():
        expire.setdefault(j,[]).append(ix[a])
    rem=sum(z.mode=="uncertain" for z in events)
    rule=(exact_count,exact_count) if exact_count is not None else relaxed
    if rule is not None:
        lo,hi=rule
        if type(lo) is not int or type(hi) is not int or not 0<=lo<=hi<=128:
            raise ValueError("count limit")
    start=tuple(None for _ in actors)
    states={start:1}
    peak=1
    work=0
    for j,item in enumerate(events):
        if item.mode=="denied":
            continue
        s=item.step
        a=ix[s.a]
        b=ix[s.b] if s.b is not None else None
        unsure=item.mode=="uncertain"
        if s.role=="anchor":
            if a in ready or unsure:
                return Possibility("unsupported",visits=work,peak_states=peak)
            ready.add(a)
        elif a not in ready or s.role=="transfer" and (b not in ready or a==b):
            return Possibility("unsupported",visits=work,peak_states=peak)
        if unsure:
            rem-=1
        mask=(((1<<(hi+1))-1)^((1<<max(0,lo-rem))-1)) if rule is not None else 1
        next={}
        for stub,seen in states.items():
            for did in (False,True) if unsure else (True,):
                work+=1
                k=((seen<<1) if unsure and did and rule is not None else seen)&mask
                if not k:
                    continue
                z=list(stub)
                if did:
                    if s.role=="anchor":
                        z[a]=s.value
                    elif s.role=="observe":
                        if z[a]!=s.value:
                            continue
                    elif s.role=="add":
                        z[a]+=s.value
                    elif s.role in ("sub","transfer"):
                        z[a]-=s.value
                        if z[a]<0:
                            continue
                        if s.role=="transfer":
                            z[b]+=s.value
                    else:
                        return Possibility("unsupported",visits=work,peak_states=peak)
                for v in expire.get(j,()):
                    z[v]=None
                x=tuple(z)
                next[x]=next.get(x,0)|k
                if len(next)>cap:
                    return Possibility("resource_bound",visits=work,peak_states=cap)
        states=next
        peak=max(peak,len(states))
        if not states:
            return Possibility("inconsistent",visits=work,peak_states=peak)
    if target not in ready:
        return Possibility("unsupported",visits=work,peak_states=peak)
    vals=tuple(sorted({z[target]/scale for z,k in states.items()
                       if rule is None or k & (((1<<(hi+1))-1)^((1<<lo)-1))}))
    return Possibility(("inconsistent" if not vals else "proved" if len(vals)==1 else "ambiguous"),
                       vals,work,peak)
