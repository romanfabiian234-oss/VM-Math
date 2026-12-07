"""Find an informative one-step question without enumerating whole histories."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Answers:
    status:str
    possible:tuple=()
    options:tuple=()
    visits:int=0


def tagged(steps,who,scale=1,*,cap=4096,project=True):
    if not 1<=cap<=8192 or len(steps)>128 or scale<=0:
        raise ValueError("inference bound")
    people=sorted({who,*(x.a for x in steps),*(x.b for x in steps if x.b is not None)})
    idx={p:i for i,p in enumerate(people)}
    expiry={}
    if project:
        touched={}
        for j,e in enumerate(steps):
            for p in (e.a,e.b):
                if p and p!=who:
                    touched[p]=j
        for p,j in touched.items():
            expiry.setdefault(j,[]).append(idx[p])
    questions=tuple(j for j,r in enumerate(steps) if r.role=="either")
    bit={j:1<<k for k,j in enumerate(questions)}
    known=set()
    work=0
    states={tuple(None for _ in people):(0,0)}
    for j,s in enumerate(steps):
        a=idx[s.a]
        b=idx[s.b] if s.b is not None else None
        if s.role=="anchor":
            if a in known:
                return Answers("unsupported",visits=work)
            known.add(a)
        elif a not in known or s.role in ("transfer","either") and (b not in known or a==b):
            return Answers("unsupported",visits=work)
        nxt={}
        for prior,(fw,bw) in states.items():
            dirs=(0,1) if s.role=="either" else (0,)
            for swap in dirs:
                work+=1
                row=list(prior)
                f,g=fw,bw
                if s.role=="anchor":
                    row[a]=s.value
                elif s.role=="add":
                    row[a]+=s.value
                elif s.role=="sub":
                    row[a]-=s.value
                    if row[a]<0:
                        continue
                elif s.role=="observe":
                    if row[a]!=s.value:
                        continue
                elif s.role in ("either","transfer"):
                    x,y=(b,a) if swap else (a,b)
                    row[x]-=s.value
                    row[y]+=s.value
                    if row[x]<0:
                        continue
                    if s.role=="either":
                        if swap:
                            g|=bit[j]
                        else:
                            f|=bit[j]
                else:
                    return Answers("unsupported",visits=work)
                for idx2 in expiry.get(j,()):
                    row[idx2]=None
                row=tuple(row)
                o,p=nxt.get(row,(0,0))
                nxt[row]=f|o,g|p
                if len(nxt)>cap:
                    return Answers("resource_bound",visits=work)
        states=nxt
        if not states:
            return Answers("inconsistent",visits=work)
    if idx[who] not in known:
        return Answers("unsupported",visits=work)
    results={j:[set(),set()] for j in questions}
    possible=set()
    for p,(a,b) in states.items():
        g=p[idx[who]]/scale
        possible.add(g)
        for j in questions:
            c=bit[j]
            if a&c:
                results[j][0].add(g)
            if b&c:
                results[j][1].add(g)
    summaries=tuple((j,tuple(sorted(u)),tuple(sorted(v))) for j,(u,v) in results.items())
    return Answers("complete",tuple(sorted(possible)),summaries,work)


def pick_question(answer):
    """Minimize the largest remaining set, without assuming response probabilities."""
    if answer.status!="complete" or len(answer.possible)<=1:
        return None
    choices=[(max(len(a),len(b)),len(set(a)&set(b)),i)
             for i,a,b in answer.options if a and b]
    if not choices or min(choices)[0]>=len(answer.possible):
        return None
    return min(choices)[2]
