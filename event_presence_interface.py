"""Explicit presence and gross-total controls for the bounded ledger demo."""
from fractions import Fraction as Q
import re
from event_aggregate import adaptive_aggregate,rational_weights
from event_identity import unique_events
from event_presence import compile_case
from narrative_ground import VAL,UNITS,clean,query,split_clauses
from presence_bitset import packed

GROSS=rf"the total amount moved by unresolved occurrences was {VAL}"


def run(text,question,mode):
    if mode=="identity":
        y=unique_events(text,question)
        return {"status":"unresolved" if y.status=="resource_bound" else y.status,
                "possible":[str(v) for v in y.values],"repeated_reports":y.repeated}
    if mode!="presence":
        raise ValueError("unknown assertion mode")
    lines=split_clauses(text)
    q=query(question)
    if not lines or not q:
        return {"status":"unsupported"}
    mt=re.fullmatch(GROSS,clean(lines[-1]))
    rest=lines[:-1] if mt else lines
    p=compile_case(". ".join(rest),question)
    if not p:
        return {"status":"unsupported"}
    ev,who,scale,count=p
    try:
        if mt:
            # Do not silently drop one of two different declared constraints.
            if count is not None:
                return {"status":"unsupported","reason":"joint count and total not supported"}
            k,ratio=UNITS[mt["unit"]]
            if k!=q[1][0]:
                return {"status":"unsupported","reason":"incompatible gross unit"}
            total=Q(mt["amount"])*ratio
            if k=="count" and total.denominator!=1:
                return {"status":"unsupported"}
            if any(x.step.role!="transfer" for x in ev if x.mode=="uncertain"):
                return {"status":"unsupported","reason":"gross scope needs explicitly unresolved transfers"}
            n,bank=rational_weights(total,{i:e.step.value for i,e in enumerate(ev)
                                          if e.mode=="uncertain"})
            _,a=adaptive_aggregate(ev,who,n,weights=bank,scale=scale,cap=2048)
        else:
            a=packed(*p,cap=2048)
    except OverflowError:
        return {"status":"unresolved","reason":"exact scale exceeds bound"}
    if a.status=="resource_bound":
        return {"status":"unresolved","reason":"state bound reached"}
    return {"status":a.status,"possible":[str(v) for v in a.values]}
