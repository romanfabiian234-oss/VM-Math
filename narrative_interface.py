"""Opt-in entry point for explicit ledger narratives."""
from narrative_ground import query
from narrative_window import timed
from narrative_revisions import snapshot
from narrative_joint_ledger import execute,check_arithmetic
from narrative_ambiguity import compile_story,factored
from narrative_ask import tagged,pick_question
from event_presence_interface import run as event_run


def run(spec):
    mode=spec["mode"]
    p,q=spec["context"],spec["query"]
    if not isinstance(p,str) or not isinstance(q,str) or mode not in (
            "joint","dated","recorded","ambiguous","presence","identity"):
        raise ValueError("explicit supported narrative mode")
    if mode in ("presence","identity"):
        return event_run(p,q,mode)
    if mode=="joint":
        x=execute(p,q)
        if x.status!="unsupported":
            who,(_,scale)=query(q)
            if not check_arithmetic(x.trace,x,who,scale):
                raise ArithmeticError("ledger transitions did not replay")
        return {"status":x.status,"value":str(x.amount) if x.amount is not None else None,
                "proof_steps":len(x.trace)}
    if mode in ("dated","recorded"):
        g=timed(p,q) if mode=="dated" else snapshot(p,q)
        return {"status":g.status,"value":str(g.amount) if g.amount is not None else None}
    prepared=compile_story(p,q)
    if prepared is None:
        return {"status":"unsupported"}
    f=factored(*prepared)
    if f.status=="resource_bound":
        return {"status":"unresolved","reason":"state bound reached"}
    out={"status":f.status,"possible":[str(k) for k in f.values]}
    if f.status=="ambiguous":
        x=tagged(*prepared,cap=1024)
        ix=pick_question(x)
        if ix is not None and x.possible==f.values:
            step=prepared[0][ix]
            # The question is an optional suggestion, not a user-directed send.
            among=next((a,b) for j,a,b in x.options if j==ix)
            out["clarification"]={"event_index":ix,
                                  "who_gave":[step.a,step.b],
                                  "worst_remaining":max(map(len,among))}
    return out
