"""Minimum-cost selection of noiseless rational measurements for one target."""
from dataclasses import dataclass
from fractions import Fraction as Q
from heapq import heappop,heappush
from linear_goal import check_growth,parse,update


@dataclass(frozen=True)
class Measurement:
    row:dict
    cost:int


@dataclass(frozen=True)
class Selection:
    status:str
    cost:int|None=None
    indices:tuple=()
    visits:int=0


def residual(v,basis):
    out=dict(v)
    for key,row in sorted(basis.items()):
        if key in out:
            update(out,row,-out[key])
    check_growth(*out.values())
    return out


def insert(basis,v):
    r=residual(v,basis)
    if not r:
        return basis
    k=min(r)
    other=dict(basis)
    other[k]={i:c/r[k] for i,c in r.items()}
    check_growth(*other[k].values())
    return other


def span(rows):
    b={}
    for r in rows:
        b=insert(b,r)
    return b


def problem(n,known,target,choices):
    if len(choices)>16 or any(type(c.cost) is not int or not 1<=c.cost<=1000 for c in choices):
        raise ValueError("invalid measurement options")
    clean,q=parse(n,tuple((r,0) for r in known)+tuple((x.row,0) for x in choices),target)
    b=span(r for r,rhs in clean[:len(known)])
    return residual(q,b),tuple((residual(r,b),c.cost)
                              for (r,_),c in zip(clean[len(known):],choices))


def choose(n,known,target,choices,*,strategy="exact",max_visits=30000):
    if not 1<=max_visits<=65536:
        raise ValueError("visit bound")
    goal,data=problem(n,known,target,choices)
    if not goal:
        return Selection("identified",0,(),0)
    if residual(goal,span(r for r,c in data)):
        return Selection("unidentifiable",visits=0)
    if strategy in ("rank","greedy","direct"):
        indices,left,base,cost=[],list(range(len(data))),{},0
        while left:
            rq=residual(goal,base)
            if not rq:
                return Selection("identified",cost,tuple(indices),len(indices))
            options=[(i,insert(base,data[i][0])) for i in left]
            options=[(i,b) for i,b in options if b is not base]
            if not options:
                break
            if strategy=="direct":
                paths=[(i,b) for i,b in options if not residual(goal,b)]
                if not paths:
                    return Selection("no_single_measurement")
                i,b=min(paths,key=lambda p:(data[p[0]][1],p[0]))
            elif strategy=="rank":
                i,b=min(options,key=lambda p:(data[p[0]][1],p[0]))
            else:
                def priority(pair):
                    i,b=pair
                    rg=residual(goal,b)
                    # Heuristic only: sparsity reduction is not equivalent to span.
                    return (bool(rg), -Q(len(rq)-len(rg),data[i][1]), data[i][1],i)
                i,b=min(options,key=priority)
            indices.append(i)
            left.remove(i)
            base=b
            cost+=data[i][1]
        return Selection("identified",cost,tuple(indices),len(indices))
    if strategy!="exact":
        raise ValueError("unknown strategy")

    # A partial witness can only be optimal once popped in nondecreasing cost.
    # Zero or dependent rows cannot help a minimum-cost witness.
    queued=[(0,(),{})]
    visits=0
    while queued:
        fee,pick,b=heappop(queued)
        visits+=1
        if visits>max_visits:
            return Selection("resource_bound",visits=visits-1)
        if not residual(goal,b):
            return Selection("identified",fee,pick,visits)
        for j in range(pick[-1]+1 if pick else 0,len(data)):
            r,c=data[j]
            p=insert(b,r)
            if p is not b:
                heappush(queued,(fee+c,(*pick,j),p))
    return Selection("unidentifiable",visits=visits)


def certify_value(n,known,target,choices,indices,values):
    """Independent certificate once selected observations have actual values."""
    from linear_goal import solve,verify
    rows=tuple(known)+tuple((choices[j].row,v) for j,v in zip(indices,values,strict=True))
    result=solve(n,rows,target)
    if not verify(n,rows,target,result):
        raise ArithmeticError("verification failed")
    return result


def choose_pruned(n,known,target,choices,*,max_visits=30000):
    """Noiseless optimum with proportional replacement and suffix pruning."""
    if not 1<=max_visits<=65536:
        raise ValueError("visit bound")
    goal,data=problem(n,known,target,choices)
    if not goal:
        return Selection("identified",0,(),0)
    reps={}
    for i,(r,c) in enumerate(data):
        if not r:
            continue
        key=tuple((j,v/r[min(r)]) for j,v in sorted(r.items()))
        if key not in reps or (c,i)<reps[key]:
            reps[key]=(c,i)
    reduced=sorted(reps.values(),key=lambda item:item[1])
    suffix=[{} for _ in range(len(reduced)+1)]
    for j in range(len(reduced)-1,-1,-1):
        r,_=data[reduced[j][1]]
        suffix[j]=insert(suffix[j+1],r)
    if residual(goal,suffix[0]):
        return Selection("unidentifiable",visits=0)
    queue=[(0,(),{})]
    visits=0
    while queue and visits<max_visits:
        cost,chosen,b=heappop(queue)
        visits+=1
        if not residual(goal,b):
            return Selection("identified",cost,tuple(reduced[i][1] for i in chosen),visits)
        pos=chosen[-1]+1 if chosen else 0
        for j in range(pos,len(reduced)):
            c,index=reduced[j]
            r,_=data[index]
            extended=insert(b,r)
            if extended is b:
                continue
            reachable=extended
            for v in suffix[j+1].values():
                reachable=insert(reachable,v)
            if not residual(goal,reachable):
                heappush(queue,(cost+c,(*chosen,j),extended))
    return Selection("resource_bound" if queue else "unidentifiable",visits=visits)
