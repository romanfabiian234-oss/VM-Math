"""Joint gross measurements over one event set, with chronological replay."""
from dataclasses import dataclass,replace
from event_presence import possible
from ledger_lattice import possible_lattice
from narrative_ambiguity import Possibility


@dataclass(frozen=True)
class PairTotal:
    result:Possibility
    candidates:int=0
    pruned:int=0
    precomputed:int=0


def measure(events,who,observed,coefficients,*,mode="joint",cap=4096,replay_cap=4096):
    if (mode not in ("joint","marginal") or len(observed)!=2 or len(events)>128 or
        any(type(x) is not int or x<0 or x.bit_length()>1024 for x in observed) or
        not 1<=cap<=8192 or not 1<=replay_cap<=8192):
        raise ValueError("joint scope contract")
    indices={i for i,e in enumerate(events) if e.mode=="uncertain"}
    if not coefficients.keys()<=indices or any(len(row)!=2 or
            any(type(v) is not int or v<0 or v.bit_length()>1024 for v in row)
            for row in coefficients.values()):
        raise ValueError("invalid joint scope or coefficients")
    selected=tuple((i,a,b) for i,(a,b) in sorted(coefficients.items()) if a or b)
    xx,yy=observed
    m=len(selected)
    lattice=possible_lattice(tuple((a,b) for _,a,b in selected),observed)
    if lattice is False:
        return PairTotal(Possibility("inconsistent"))
    suffix=[set() for _ in range(m+1)]
    suffix[-1]={(0,0)}
    ax=[0]*(m+1)
    ay=[0]*(m+1)
    if mode=="joint":
        for i in range(m-1,-1,-1):
            j,a,b=selected[i]
            tail=suffix[i+1]
            nxt=tail|{(u+a,v+b) for u,v in tail if u+a<=xx and v+b<=yy}
            if len(nxt)>cap:
                return PairTotal(Possibility("resource_bound"),precomputed=len(nxt))
            suffix[i]=nxt
    else:
        if max(xx,yy)>32768:
            return PairTotal(Possibility("resource_bound"))
        ax[-1]=ay[-1]=1
        amask=(1<<(xx+1))-1
        bmask=(1<<(yy+1))-1
        for i in range(m-1,-1,-1):
            _,a,b=selected[i]
            ax[i]=(ax[i+1] | (ax[i+1]<<a if a<=xx else 0))&amask
            ay[i]=(ay[i+1] | (ay[i+1]<<b if b<=yy else 0))&bmask
    todo=[(0,xx,yy,0)]
    replays=pruned=work=0
    ans=set()
    while todo:
        i,x,y,f=todo.pop()
        work+=1
        if work>cap*16:
            status="resource_bound"
            ans.clear()
            break
        if not 0<=x<=xx or not 0<=y<=yy:
            pruned+=1
            continue
        if (mode=="joint" and (x,y) not in suffix[i] or mode=="marginal" and
            (not (ax[i]>>x)&1 or not (ay[i]>>y)&1)):
            pruned+=1
            continue
        if i==m:
            if replays>=replay_cap:
                status="resource_bound"
                ans.clear()
                break
            fixed={j:("confirmed" if f&(1<<k) else "denied") for k,(j,a,b) in enumerate(selected)}
            post=tuple(replace(e,mode=fixed.get(j,e.mode)) for j,e in enumerate(events))
            v=possible(post,who,cap=cap)
            replays+=1
            if v.status in ("unsupported","resource_bound"):
                status=v.status
                ans.clear()
                break
            ans.update(v.values)
            continue
        _,a,b=selected[i]
        todo.append((i+1,x,y,f))
        todo.append((i+1,x-a,y-b,f|(1<<i)))
    else:
        status="inconsistent" if not ans else "proved" if len(ans)==1 else "ambiguous"
    computed=sum(map(len,suffix)) if mode=="joint" else sum(x.bit_count()+y.bit_count()
                                                         for x,y in zip(ax,ay))
    return PairTotal(Possibility(status,tuple(sorted(ans)),work),replays,pruned,computed)
