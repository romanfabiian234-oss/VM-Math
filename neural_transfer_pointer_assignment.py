"""Frozen constrained pointer decoding; no text labels or arithmetic scores."""
from __future__ import annotations

from itertools import product
from math import exp, isfinite, log

import torch

POINTER_KEYS=("initial","event1","event2")
OP_KEYS=("op1","op2")
PER_HEAD_LIMIT=12
GUARDED_RELATIVE_FLOOR=.50


def _vector(logits,key,row):
    t=logits[key]
    if not isinstance(t,torch.Tensor) or t.ndim not in (1,2) or not t.is_floating_point():
        raise ValueError(f"{key} must be a floating 1D/2D tensor")
    if t.ndim==2:
        if not 0 <= row < len(t):
            raise ValueError("row outside logits batch")
        t=t[row]
    return t.detach().to(device="cpu",dtype=torch.float64)


def _plan(seq,ops):
    i,a,b=seq
    return [i,ops[0],a,ops[1],b]


def _collision(seq,ops):
    return {"effective_collision": len({seq[0],*(p for p,o in zip(seq[1:],ops) if o)}) <
                                   1+sum(bool(o) for o in ops),
            "original_collision": len(set(seq)) < len(seq)}


def assign(logits, *, row=0, num_count=None, mode="strict"):
    """Assign same argmax op labels; preserve answerability as an outside gate.

    The optional num_count counts real physical decimal slots. If omitted, the
    upstream masked-logit convention (-1e9) determines padding. A neutral
    event gets its own physical slot whenever enough slots exist; otherwise
    it can be absent (-1). No event can reuse a committed source index.
    """
    if mode not in ("baseline","strict","guarded"):
        raise ValueError("unknown assignment mode")
    if type(row) is not int or row<0:
        raise ValueError("invalid row")
    ptrs=[_vector(logits,key,row) for key in POINTER_KEYS]
    if len({len(p) for p in ptrs})!=1:
        raise ValueError("pointer inventory widths disagree")
    w=len(ptrs[0])
    if num_count is not None and (type(num_count) is not int or not 0<=num_count<=w):
        raise ValueError("invalid physical inventory count")
    cap=w if num_count is None else num_count
    op_logits=[_vector(logits,key,row) for key in OP_KEYS]
    if any(len(o)!=3 or not torch.isfinite(o).all() for o in op_logits):
        raise ValueError("invalid opcode logits")
    ops=[int(o.argmax())-1 for o in op_logits]
    eligible=[j for j in range(cap) if all(isfinite(float(p[j])) and float(p[j])>-1e8 for p in ptrs)]
    base={"mode":mode,"plan":None,"status":"refused","reason":"no_physical_numeric_slots",
          "unconstrained_plan":None,"original_collision":False,"effective_collision":False,
          "changed":False,"relative_probability":None,"joint_log_probability":None,
          "unconstrained_log_probability":None,"combinations_considered":0,"combinations_scored":0,
          "candidate_pointer_counts":[0,0,0],"physical_numeric_slots":len(eligible),
          "guarded_relative_floor":GUARDED_RELATIVE_FLOOR}
    if not eligible:
        return base
    probs=[dict(zip(eligible,p[eligible].log_softmax(0).tolist())) for p in ptrs]
    ordered=[sorted(eligible,key=lambda j:(-p[j], j)) for p in probs]
    raw=tuple(li[0] for li in ordered);raw_score=sum(p[j] for p,j in zip(probs,raw))
    base.update(_collision(raw,ops),unconstrained_plan=_plan(raw,ops),
                unconstrained_log_probability=raw_score)
    if mode=="baseline":
        return {**base,"plan":_plan(raw,ops),"status":"selected","reason":"independent_argmax",
                "relative_probability":1.,"joint_log_probability":raw_score}

    # A head outside its own top three eligible IDs cannot be needed by the
    # optimal 3-way injection: at most two of those better IDs are occupied.
    # Retain up to twelve for transparent bounded enumeration and exact ties.
    lists=[li[:PER_HEAD_LIMIT] for li in ordered]
    if len(eligible)<3:
        for f,o in enumerate(ops,1):
            if o==0:
                lists[f]=[-1,*lists[f]][:PER_HEAD_LIMIT]
    base["candidate_pointer_counts"]=[len(x) for x in lists]
    best,best_key=None,None
    for seq in product(*lists):
        base["combinations_considered"]+=1
        concrete=[j for j in seq if j != -1]
        if len(set(concrete))!=len(concrete):
            continue
        base["combinations_scored"]+=1
        score=sum(p[j] if j!=-1 else p[r] for p,j,r in zip(probs,seq,raw))
        # Keep as many real event pointer assignments as feasible before
        # using an absent neutral slot. Prefer smaller physical index on tie.
        key=(-len(concrete),-score,tuple(w if j==-1 else j for j in seq))
        if best_key is None or key<best_key:
            best,best_key=seq,key
    if best is None:
        return {**base,"reason":"no_distinct_eligible_assignment"}
    score=-best_key[1]; ratio=exp(min(0.,score-raw_score))
    details={**base,"joint_log_probability":score,"relative_probability":ratio,
             "best_feasible_plan":_plan(best,ops)}
    if mode=="guarded" and score-raw_score<log(GUARDED_RELATIVE_FLOOR):
        return {**details,"reason":"weak_assignment_relative_to_independent_argmax"}
    return {**details,"plan":_plan(best,ops),"changed":best!=raw,"status":"selected",
            "reason":"constrained_assignment" if best!=raw else "independent_argmax_already_legal"}
