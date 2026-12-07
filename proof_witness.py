"""A proposed learned proof is accepted only if replay of its premises succeeds."""
from dataclasses import dataclass

import numpy as np

from learned_proof import forward


@dataclass(frozen=True)
class Proof:
    status:str
    ordered_rule_indices:tuple[int,...]
    rounds:int
    visited:int


def select(weights,size,facts,rules,goals,*,max_rounds=None):
    r=tuple(rules)
    known=set(facts)
    traced={}
    nodes=0
    limit=size if max_rounds is None else max_rounds
    if not goals or not set(goals)<=set(range(size)):
        raise ValueError('bounded goals required')
    a=np.array([x for x,y,z in r],dtype=np.intp)
    b=np.array([0 if y is None else y for x,y,z in r],dtype=np.intp)
    binary=np.array([y is not None for x,y,z in r],np.float32)
    bits=np.zeros(size,np.float32)
    bits[list(known)]=1
    turns=0
    while not set(goals)<=known and turns<limit:
        turns+=1
        view=np.stack((binary,bits[a],bits[b]*binary),axis=1)
        p=forward(weights,view)
        proposals={}
        for j,(x,y,z) in enumerate(r):
            nodes+=1
            if z in known or p[j]<.5 or x not in known or (y is not None and y not in known):
                continue
            if z not in proposals or p[j]>p[proposals[z]]:
                proposals[z]=j
        if not proposals:
            break
        for z,j in proposals.items():
            traced[z]=(turns,j)
            bits[z]=1
        known.update(proposals)
    if not set(goals)<=known:
        return Proof('unresolved',(),turns,nodes)
    selected=set()
    pending=list(goals)
    while pending:
        g=pending.pop()
        if g in traced:
            tm,j=traced[g]
            if j in selected:
                continue
            selected.add(j)
            x,y,_=r[j]
            pending.append(x)
            if y is not None:
                pending.append(y)
    indices=tuple(sorted(selected,key=lambda j:(traced[r[j][2]][0],j)))
    if not replay(facts,r,goals,indices):
        return Proof('unresolved',(),turns,nodes)
    return Proof('proved',indices,turns,nodes)


def replay(facts,rules,goals,indices):
    evidence=set(facts)
    for j in indices:
        if type(j) is not int or not 0<=j<len(rules):
            return False
        a,b,c=rules[j]
        if a not in evidence or b is not None and b not in evidence:
            return False
        evidence.add(c)
    return set(goals)<=evidence
