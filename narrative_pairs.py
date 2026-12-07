"""Exact two-question marginals by bitset propagation over merged balance states."""
from dataclasses import dataclass
from itertools import combinations
from narrative_ask import tagged


@dataclass(frozen=True)
class PairAnswers:
    status:str
    possible:tuple=()
    joint:tuple=()
    visits:int=0


def paired(steps,who,scale=1,*,cap=4096):
    events=tuple(j for j,s in enumerate(steps) if s.role=="either")
    if not 1<=cap<=8192 or len(steps)>128 or len(events)>24 or scale<=0:
        raise ValueError("pair inference bound")
    pairs=tuple(combinations(events,2))
    if not pairs:
        a=tagged(steps,who,scale,cap=cap)
        return PairAnswers(a.status,a.possible,(),a.visits)
    use={j:[0,0] for j in events}
    for k,(i,j) in enumerate(pairs):
        use[i][0]|=1<<k
        use[j][1]|=1<<k
    # At time zero all four assignments are still possible for each pair.
    # Each actual direction removes inconsistent assignments for every pair it touches.
    bits=(1<<len(pairs))-1
    restrictions={}
    for j,(first,second) in use.items():
        restrictions[j]=tuple(
            tuple(bits & ~(first if slot//2!=direction else 0)
                       & ~(second if slot%2!=direction else 0) for slot in range(4))
            for direction in (0,1))
    people=sorted({who,*(s.a for s in steps),*(s.b for s in steps if s.b is not None)})
    indices={k:i for i,k in enumerate(people)}
    expiry={}
    touch={}
    for i,s in enumerate(steps):
        for p in (s.a,s.b):
            if p is not None and p!=who:
                touch[p]=i
    for k,v in touch.items():
        expiry.setdefault(v,[]).append(indices[k])
    states={tuple(None for _ in people):(bits,)*4}
    ready=set()
    visits=0
    for j,s in enumerate(steps):
        a=indices[s.a]
        b=indices[s.b] if s.b is not None else None
        if s.role=="anchor":
            if a in ready:
                return PairAnswers("unsupported",visits=visits)
            ready.add(a)
        elif a not in ready or s.role in ("transfer","either") and (b not in ready or a==b):
            return PairAnswers("unsupported",visits=visits)
        current={}
        is_choice=s.role=="either"
        for state,mask in states.items():
            for f in (0,1) if is_choice else (0,):
                visits+=1
                w=list(state)
                if s.role=="anchor":
                    w[a]=s.value
                elif s.role=="add":
                    w[a]+=s.value
                elif s.role=="observe":
                    if w[a]!=s.value:
                        continue
                elif s.role=="sub":
                    w[a]-=s.value
                    if w[a]<0:
                        continue
                elif s.role in ("transfer","either"):
                    donor,taker=(b,a) if f else (a,b)
                    w[donor]-=s.value
                    if w[donor]<0:
                        continue
                    w[taker]+=s.value
                else:
                    return PairAnswers("unsupported",visits=visits)
                if is_choice:
                    masked=tuple(x&y for x,y in zip(mask,restrictions[j][f]))
                else:
                    masked=mask
                for i2 in expiry.get(j,()):
                    w[i2]=None
                key=tuple(w)
                current[key]=tuple(x|y for x,y in zip(masked,current.get(key,(0,0,0,0))))
                if len(current)>cap:
                    return PairAnswers("resource_bound",visits=visits)
        states=current
        if not states:
            return PairAnswers("inconsistent",visits=visits)
    if indices[who] not in ready:
        return PairAnswers("unsupported",visits=visits)
    ans=set()
    out=[[set() for a in range(4)] for _ in pairs]
    for p,flags in states.items():
        q=p[indices[who]]/scale
        ans.add(q)
        for j in range(len(pairs)):
            z=1<<j
            for k,flag in enumerate(flags):
                if flag&z:
                    out[j][k].add(q)
    return PairAnswers("complete",tuple(sorted(ans)),tuple(
        (i,j,tuple(tuple(sorted(s)) for s in bank)) for (i,j),bank in zip(pairs,out)),visits)


def policy(answer,method):
    """A policy may stop after one question if the second can't improve a branch."""
    if answer.status!="complete" or not answer.joint:
        return len(answer.possible),None,()
    table={}
    for i,j,ss in answer.joint:
        for left,right,s in ((i,j,ss),(j,i,(ss[0],ss[2],ss[1],ss[3]))):
            for f in (0,1):
                a,b=map(set,s[2*f:2*f+2])
                box=table.setdefault(left,{})
                old=box.get(f)
                worst=max(len(a),len(b))
                option=(worst,right,a|b)
                if old is None or (worst,right)<old[:2]:
                    box[f]=option
    before=len(answer.possible)
    single=lambda j:max(len(w[2]) for w in table[j].values())
    cost=lambda j:(max(w[0] for w in table[j].values()),
                   sum(w[0] for w in table[j].values()),j)
    if method=="greedy":
        ix=min(table,key=lambda j:(single(j),j))
    elif method=="last":
        ix=max(table)
    elif method=="optimal":
        ix=min(table,key=cost)
    else:
        raise ValueError("declared question policy")
    if cost(ix)[0]>=before:
        return before,None,()
    return cost(ix)[0],ix,tuple((f,w[1]) for f,w in table[ix].items()
                               if w[0]<len(w[2]))


def budgeted_policy(answer,costs,budget):
    """Select up to two conditional questions under an explicit path cost bound."""
    if type(budget) is not int or not 0<=budget<=20:
        raise ValueError("inquiry budget")
    if any(type(k) is not int or type(v) is not int or v<1 for k,v in costs.items()):
        raise ValueError("positive costs")
    best=(len(answer.possible),0,None,())
    if answer.status!="complete":
        return best
    facts={}
    for i,j,c in answer.joint:
        for f in (0,1):
            row=c[2*f:2*f+2]
            col=(c[f],c[2+f])
            facts.setdefault(i,{}).setdefault(f,{})[j]=row
            facts.setdefault(j,{}).setdefault(f,{})[i]=col
    for j in sorted(facts):
        one=costs.get(j)
        if one is None or one>budget:
            continue
        choices={}
        for f,sub in facts[j].items():
            ar=next(iter(sub.values()))
            whole=len(set(ar[0])|set(ar[1]))
            if whole:
                choices[f]=[(whole,0,None)]+[
                    (max(map(len,answers)),costs[k],k) for k,answers in sub.items()
                    if k in costs and one+costs[k]<=budget and all(answers)]
        if not choices:
            continue
        after=max(min(x[0] for x in v) for v in choices.values())
        expense=one
        paths=[]
        for f,v in choices.items():
            w=min((x for x in v if x[0]<=after),key=lambda z:(z[1],z[0]))
            expense=max(expense,one+w[1])
            if w[2] is not None:
                paths.append((f,w[2]))
        if (after,expense)<best[:2]:
            best=(after,expense,j,tuple(paths))
    return best
