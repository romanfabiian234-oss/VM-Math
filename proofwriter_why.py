"""Certificate replay for actual grounded ProofWriter unary and binary rules."""
from collections import defaultdict,deque
from dataclasses import dataclass

from proofwriter_owa import Atom,Unsupported,V,decide,ground,opposite


@dataclass(frozen=True)
class Step:
    rule:int
    substituted:str


def tracked(facts,rules,extra=(),*,cap=18000):
    names={v for a in (*facts,*extra) for v in a.args}
    names.update(v for r in rules for a in (*r.body,r.head) for v in a.args if v!=V)
    if len(names)>80:
        raise Unsupported('domain bound')
    fin=set(facts)
    q=deque(sorted(fin,key=lambda a:(a.pred,a.args,a.pos)))
    waiting=defaultdict(list)
    heads=[]
    rhs=[]
    remaining=[]
    proofs={}
    for i,r in enumerate(rules):
        domain=sorted(names) if any(V in a.args for a in (*r.body,r.head)) else ('',)
        for entity in domain:
            body=frozenset(ground(a,entity) for a in r.body)
            idx=len(heads)
            if idx>=cap:
                raise Unsupported('rule expansion bound')
            heads.append(ground(r.head,entity)),rhs.append((Step(i,entity),body))
            remaining.append(len(body))
            for a in body:
                waiting[a].append(idx)
    while q:
        x=q.popleft()
        for idx in waiting[x]:
            remaining[idx]-=1
            if not remaining[idx] and heads[idx] not in fin:
                a=heads[idx]
                step,body=rhs[idx]
                proofs[a]=(len(proofs),step,body)
                fin.add(a)
                q.append(a)
    return fin,proofs


def trace(proofs,target):
    pending=[target]
    steps=[]
    used=set()
    while pending:
        a=pending.pop()
        if a not in used and a in proofs:
            used.add(a)
            k,s,body=proofs[a]
            steps.append((k,s))
            pending.extend(body)
    return tuple(step for i,step in sorted(steps))


def replay(facts,rules,query,observed):
    fs=tuple(facts)
    names={v for a in (*fs,query) for v in a.args}
    names.update(v for r in rules for a in (*r.body,r.head) for v in a.args if v!=V)
    ready=set(fs)
    for s in observed:
        if type(s.rule) is not int or not 0<=s.rule<len(rules):
            return False
        k=rules[s.rule]
        variable=any(V in a.args for a in (*k.body,k.head))
        if variable and s.substituted not in names or not variable and s.substituted!='':
            return False
        if any(ground(a,s.substituted) not in ready for a in k.body):
            return False
        ready.add(ground(k.head,s.substituted))
    return query in ready


def explain(facts,rules,q):
    z,p=tracked(facts,rules,(q,))
    status=decide(z,q)
    targets=(q,) if status=='proved' else (opposite(q),) if status=='refuted' else (
             (q,opposite(q)) if status=='inconsistent' else ())
    proofs=tuple(trace(p,t) for t in targets)
    if not all(replay(facts,rules,t,cert) for t,cert in zip(targets,proofs,strict=True)):
        return 'unresolved',()
    return status,proofs
