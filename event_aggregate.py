"""Condition uncertain events on a measured, explicitly scoped gross total."""
from dataclasses import dataclass
from math import gcd
from narrative_ambiguity import Possibility


@dataclass(frozen=True)
class Weighted:
    result:Possibility
    suffix_states:int=0
    clipped:bool=False


def infer(events,who,total,*,weights=None,scale=1,mode="suffix",cap=4096):
    if (type(total) is not int or total<0 or len(events)>128 or
        cap<1 or cap>8192 or mode not in ("suffix","range","final","divisor") or scale<=0):
        raise ValueError("aggregate bound")
    allowed={j for j,e in enumerate(events) if e.mode=="uncertain"}
    if weights is None:
        if any(events[j].step.value.denominator!=1 for j in allowed):
            raise ValueError("use integer base units or explicit aggregate coefficients")
        weights={j:int(events[j].step.value) for j in allowed}
    else:
        weights=dict(weights)
    if not weights.keys()<=allowed or any(type(v) is not int or v<0 for v in weights.values()):
        raise ValueError("explicit bank over unresolved event indices")
    # gcd normalization reduces dense bitsets without losing exact integer sums.
    div=0
    for w in weights.values():
        div=gcd(div,w)
    div=max(1,div)
    if total%div:
        return Weighted(Possibility("inconsistent"))
    need=total//div
    w=tuple(weights.get(i,0)//div for i in range(len(events)))
    remaining=[0]*(len(events)+1)
    divisors=[0]*(len(events)+1)
    for j in range(len(events)-1,-1,-1):
        remaining[j]=remaining[j+1]+w[j]
        divisors[j]=gcd(divisors[j+1],w[j])
    if need>remaining[0]:
        return Weighted(Possibility("inconsistent"))
    max_dense=20000
    alive=None
    suffix_states=0
    clipped=mode=="suffix" and need>max_dense
    if mode=="suffix" and not clipped:
        alive=[0]*(len(events)+1)
        alive[-1]=1
        mask=(1<<(need+1))-1
        for j in range(len(events)-1,-1,-1):
            prev=alive[j+1]
            alive[j]=(prev | (prev<<w[j] if w[j]<=need else 0))&mask
            suffix_states+=alive[j].bit_count()
        if not (alive[0]>>need)&1:
            return Weighted(Possibility("inconsistent"),suffix_states)
    people=sorted({who,*(e.step.a for e in events),*(e.step.b for e in events if e.step.b is not None)})
    ids={a:i for i,a in enumerate(people)}
    decided=set()
    last={}
    for j,mark in enumerate(events):
        if mark.mode=="denied":
            continue
        for p in (mark.step.a,mark.step.b):
            if p is not None and p!=who:
                last[p]=j
    expire={}
    for p,j in last.items():
        expire.setdefault(j,[]).append(ids[p])
    states={(tuple(None for _ in people),0)}
    work=0
    peak=1
    error=lambda status: Weighted(Possibility(status,visits=work,peak_states=peak),
                                  suffix_states,clipped)
    for j,mark in enumerate(events):
        if mark.mode=="denied":
            continue
        e=mark.step
        a=ids[e.a]
        b=ids[e.b] if e.b is not None else None
        if e.role=="anchor":
            if a in decided or mark.mode=="uncertain":
                return error("unsupported")
            decided.add(a)
        elif a not in decided or e.role=="transfer" and (b not in decided or a==b):
            return error("unsupported")
        after=set()
        for old,sub in states:
            for occurs in (False,True) if mark.mode=="uncertain" else (True,):
                work+=1
                s=sub+(w[j] if occurs else 0)
                if mode!="final" and not s<=need<=s+remaining[j+1]:
                    continue
                if mode=="divisor":
                    g=divisors[j+1]
                    if g and (need-s)%g:
                        continue
                if alive is not None and not (alive[j+1]>>(need-s))&1:
                    continue
                row=list(old)
                if occurs:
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
                        return error("unsupported")
                for k in expire.get(j,()):
                    row[k]=None
                after.add((tuple(row),s))
                if len(after)>cap:
                    return error("resource_bound")
        states=after
        peak=max(peak,len(states))
        if not states:
            return error("inconsistent")
    if ids[who] not in decided:
        return error("unsupported")
    truth=tuple(sorted({p[ids[who]]/scale for p,s in states if s==need}))
    status="inconsistent" if not truth else "proved" if len(truth)==1 else "ambiguous"
    return Weighted(Possibility(status,truth,work,peak),suffix_states,clipped)


def rational_weights(target,bank,*,max_den=1<<24):
    """Normalize a declared common unit; reject arithmetic blowups, never round."""
    from fractions import Fraction as Q
    from math import lcm
    if type(target) not in (int,Q) or target<0 or not 1<=max_den<=1<<24:
        raise ValueError("bounded rational reading")
    values=list(bank.values())+[target]
    den=1
    for x in values:
        if type(x) not in (int,Q) or x<0:
            raise ValueError("nonnegative rational input")
        den=lcm(den,Q(x).denominator)
        if den>max_den:
            raise OverflowError("no safe exact common scale")
    return int(target*den),{i:int(x*den) for i,x in bank.items()}


def adaptive_aggregate(events,who,total,*,weights=None,scale=1,cap=4096):
    """Recover a certified unique measured subset, then replay in original chronology."""
    from dataclasses import replace
    from event_presence import possible
    from ledger_superincreasing import greedy_certificate
    eligible={i for i,x in enumerate(events) if x.mode=="uncertain"}
    if weights is None:
        weights={i:int(events[i].step.value) for i in eligible
                 if events[i].step.value.denominator==1}
        if weights.keys()!=eligible:
            raise ValueError("integer default weights")
    else:
        weights=dict(weights)
    if (type(total) is not int or total<0 or not weights.keys()<=eligible
        or any(type(w) is not int or w<0 or w.bit_length()>2048 for w in weights.values())):
        raise ValueError("nonnegative bounded integer gross measurement")
    scope=tuple(j for j,w in weights.items() if w)
    options=tuple((weights[j],0,1<<k) for k,j in enumerate(scope))
    if options:
        p=greedy_certificate(options,(total,0))
        if p.result is not None:
            if p.result.status=="inconsistent":
                return "unique-subset",Possibility("inconsistent")
            mask=p.result.values[0]
            fixed={j:("confirmed" if mask>>k&1 else "denied") for k,j in enumerate(scope)}
            resolved=tuple(replace(e,mode=fixed.get(j,e.mode)) for j,e in enumerate(events))
            return "unique-subset",possible(resolved,who,scale,cap=cap)
    using="suffix" if total<=20000 else "divisor"
    return using,infer(events,who,total,weights=weights,scale=scale,cap=cap,mode=using).result
