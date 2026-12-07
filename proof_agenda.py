"""Exact worklist reasoning without rescanning unrelated premises."""
from collections import defaultdict,deque

from proof_witness import Proof,replay


def agenda(facts,rules,goals,*,work_cap=1_000_000):
    r=tuple(rules)
    known=set(facts)
    target=set(goals)
    if type(work_cap) is not int or work_cap<1:
        raise ValueError('valid work cap required')
    incoming=defaultdict(list)
    remaining=[]
    for k,(a,b,c) in enumerate(r):
        pre={a} if b is None else {a,b}
        remaining.append(len(pre))
        for p in pre:
            incoming[p].append(k)
    q=deque(sorted(known))
    when={}
    visits=0
    while q and not target<=known:
        a=q.popleft()
        for k in incoming[a]:
            visits+=1
            if visits>work_cap:
                return Proof('unresolved',(),0,visits)
            remaining[k]-=1
            if remaining[k]==0:
                dest=r[k][2]
                if dest not in known:
                    known.add(dest)
                    when[dest]=(len(when),k)
                    q.append(dest)
    if not target<=known:
        return Proof('unresolved',(),0,visits)
    path=list(target)
    selected=set()
    while path:
        t=path.pop()
        if t in when:
            order,idx=when[t]
            token=(order,idx)
            if token in selected:
                continue
            selected.add(token)
            a,b,c=r[idx]
            path.append(a)
            if b is not None:
                path.append(b)
    reduced=tuple(j for _,j in sorted(selected))
    if not replay(facts,r,goals,reduced):
        return Proof('unresolved',(),0,visits)
    return Proof('proved',reduced,0,visits)
