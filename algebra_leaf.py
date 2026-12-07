"""Exact leaf elimination with lifted full-system certificates."""
from collections import defaultdict,deque
from dataclasses import replace
from fractions import Fraction as Q
from linear_goal import check_growth,dot,parse,solve,verify


def reduce(n,rows,target):
    norm,q=parse(n,rows,target)
    col=defaultdict(set)
    for i,(a,b) in enumerate(norm):
        for v in a:
            col[v].add(i)
    todo=deque(v for v,w in col.items() if len(w)==1 and v not in q)
    active=set(range(len(norm)))
    eliminated=[]
    while todo:
        v=todo.popleft()
        if v in q or len(col[v])!=1:
            continue
        i=next(iter(col[v]))
        if i not in active:
            continue
        active.remove(i)
        a,b=norm[i]
        eliminated.append((i,v))
        for w in a:
            col[w].remove(i)
            if len(col[w])==1 and w not in q:
                todo.append(w)
    return norm,q,tuple(sorted(active)),tuple(eliminated)


def lifted(n,rows,target):
    norm,q,active,removed=reduce(n,rows,target)
    vals=tuple(norm[j] for j in active)
    out=solve(n,vals,q)
    lifted_weights=tuple((active[i],w) for i,w in out.weights)
    def backfill(sample):
        state=dict(enumerate(sample))
        for row,pivot in reversed(removed):
            a,b=norm[row]
            di=dict(a)
            den=di.pop(pivot)
            state[pivot]=(b-dot(di,state))/den
            check_growth(state[pivot])
        return tuple(state[i] for i in range(n))
    p=replace(out,weights=lifted_weights,samples=tuple(backfill(s) for s in out.samples))
    if not verify(n,rows,target,p):
        raise ArithmeticError("exact witness could not be lifted")
    return p,len(active),len(removed)
