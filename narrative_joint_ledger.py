"""Joint source and destination constraints, beyond target-only arithmetic."""
from dataclasses import dataclass
from fractions import Fraction as Q
from narrative_ground import decode,query,split_clauses


@dataclass(frozen=True)
class LedgerOutcome:
    status:str
    amount:Q|None=None
    trace:tuple=()


def execute(text,question):
    target=query(question)
    if not target or len(text)>4000:
        return LedgerOutcome("unsupported")
    who,(dim,sc)=target
    values={}
    witness=[]
    for j,clause in enumerate(split_clauses(text)):
        event=decode(clause)
        if event is None:
            return LedgerOutcome("unsupported")
        op,z,d,a,b,span=(event.role,event.amount,event.dimension,event.actor,
                        event.recipient,event.span)
        if op=="ignore":
            continue
        if d!=dim or dim=="count" and z.denominator!=1:
            return LedgerOutcome("unsupported")
        if op=="anchor":
            if a in values:
                return LedgerOutcome("unsupported")
            values[a]=z
            witness.append((j,span,op,a,None,z,None,z,None))
            continue
        if a not in values or op=="transfer" and b not in values:
            return LedgerOutcome("unsupported")
        pre=values[a]
        other=values[b] if op=="transfer" else None
        nxt=pre+z if op=="add" else pre-z
        if nxt<0:
            witness.append((j,span,op,a,b,z,pre,nxt,other))
            return LedgerOutcome("inconsistent",trace=tuple(witness))
        values[a]=nxt
        if op=="transfer":
            values[b]=other+z
        witness.append((j,span,op,a,b,z,pre,nxt,other))
    if who not in values:
        return LedgerOutcome("unsupported")
    return LedgerOutcome("proved",values[who]/sc,tuple(witness))


def check_arithmetic(trace,expected,who,scale):
    """Replay arithmetic and transfer conservation, assuming decoded source spans."""
    state={}
    order=-1
    for step,(seq,span,op,actor,receiver,z,prior,after,old_other) in enumerate(trace):
        if op not in ("anchor","add","sub","transfer") or type(z) is not Q or z<0:
            return False
        if type(seq) is not int or seq<=order or not isinstance(span,tuple) or len(span)!=2:
            return False
        order=seq
        if op=="transfer":
            if receiver==actor or receiver not in state or state[receiver]!=old_other:
                return False
        elif receiver is not None or old_other is not None:
            return False
        if op=="anchor":
            if actor in state or prior is not None or after!=z:
                return False
        else:
            if actor not in state or state[actor]!=prior:
                return False
            delta=after-prior
            if op=="add" and delta!=z or op in ("sub","transfer") and delta!=-z:
                return False
            if after<0:
                return expected.status=="inconsistent" and step==len(trace)-1
            if op=="transfer":
                after_receiver=old_other+z
                if after+after_receiver!=prior+old_other:
                    return False
                state[receiver]=after_receiver
        state[actor]=after
    return expected.status=="proved" and who in state and state[who]/scale==expected.amount
