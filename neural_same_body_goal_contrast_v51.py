"""Train-only support for contrasting two verified goals on one observed body.

Caller must independently verify equal narrative/digits and distinct supported
goals. Here identical physical numeral masks are necessary, never evidence of
the same body or the correctness of a mathematical answer.
"""

from math import log

import torch
from torch.nn import functional as F

OPS = ("+", "-", "*")
POINTERS = ("initial", "operand1", "operand2")
OP_HEADS = ("op1", "op2")
MARGIN = .5


def commuted_first_variants(plan):
    """Only the first explicit +/* source pair can be interchanged."""
    if not isinstance(plan,(tuple,list)) or len(plan)!=5:
        raise ValueError("expected two-step physical plan [i,op,j,op,k]")
    i,a,j,b,k = plan
    if (any(type(v) is not int or v < 0 for v in (i,j,k)) or len({i,j,k}) != 3
            or a not in OPS or b not in OPS):
        raise ValueError("invalid fixed-two-step physical plan")
    raw = (i,a,j,b,k)
    return (raw,(j,a,i,b,k)) if a in ("+","*") else (raw,)


def _paired_indices(size,pairs):
    if pairs is None:
        if size % 2:
            raise ValueError("adjacent pairing requires an even row count")
        pairs = [(i,i+1) for i in range(0,size,2)]
    result, used = [], set()
    for pair in pairs:
        if (not isinstance(pair,(list,tuple)) or len(pair)!=2
                or any(type(v) is not int or not 0 <= v < size or v in used for v in pair)
                or pair[0] == pair[1]):
            raise ValueError("pairing must contain disjoint observed row indices")
        result.append(tuple(pair))
        used.update(pair)
    return result


def _head_logs(logits,num_mask):
    size,width = num_mask.shape
    heads = {}
    for name in (*POINTERS,*OP_HEADS):
        z = logits[name]
        if z.shape != (size,width if name in POINTERS else len(OPS)) or not z.is_floating_point():
            raise ValueError(f"unexpected raw logit tensor for {name}")
        if z.device != num_mask.device:
            raise ValueError("raw heads and physical masks must share the same device")
        if name in POINTERS:
            if not torch.isfinite(z[num_mask]).all():
                raise ValueError("nonfinite physical pointer logit")
            # Validity of target rows is checked separately. Finite dummy
            # values on wholly empty unused rows prevent undefined gradients.
            valid = num_mask | ~num_mask.any(-1,keepdim=True)
            z = torch.where(valid,z, -torch.inf)
            z = torch.where(num_mask.any(-1,keepdim=True),z,0.)
        elif not torch.isfinite(z).all():
            raise ValueError("nonfinite raw operator logit")
        heads[name] = z.log_softmax(-1)
    return heads


def _plan_score(heads,row,variants):
    scores = []
    for i,a,j,b,k in variants:
        pp = (heads["initial"][row,i] + heads["operand1"][row,j]
              + heads["operand2"][row,k])/len(POINTERS)
        oo = (heads["op1"][row,OPS.index(a)] + heads["op2"][row,OPS.index(b)])/len(OP_HEADS)
        scores.append(pp+oo)
    # Uniform order prior: two legal orientations are not an automatic bonus
    # relative to one legal order. This is logsumexp and its cardinality term.
    return torch.logsumexp(torch.stack(scores),0)-log(len(scores))


def goal_contrast_loss(logits,plans,num_mask,*,pairs=None):
    """Softplus(.5 - own-vs-other normalized plan log score), both directions.

    Raw heads are initial/operand1/operand2 and op1/op2 (classes +,-,*).
    plans contain exact physical IDs, not numbers/answers. Only supplied paired
    rows require plans. Unpaired rows never contribute gradient.
    """
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim != 2 or num_mask.dtype != torch.bool:
        raise ValueError("expected observed physical numeral mask [batch,width]")
    size,width = num_mask.shape
    if len(plans)!=size or width < 1:
        raise ValueError("plans/mask batch disagrees")
    links = _paired_indices(size,pairs)
    heads = _head_logs(logits,num_mask)
    margins = []
    for a,b in links:
        if not torch.equal(num_mask[a],num_mask[b]):
            raise ValueError("paired numeral inventories do not match")
        av,bv = commuted_first_variants(plans[a]),commuted_first_variants(plans[b])
        if set(av) == set(bv):
            raise ValueError("same-body siblings require genuinely distinct plan targets")
        for v in (av[0],bv[0]):
            if any(j >= width or not bool(num_mask[a,j]) for j in v[::2]):
                raise ValueError("goal pair points outside raw visible numeral inventory")
        margins.append(torch.stack((_plan_score(heads,a,av)-_plan_score(heads,a,bv),
                                    _plan_score(heads,b,bv)-_plan_score(heads,b,av))))
    if margins:
        z = torch.stack(margins)
        value = F.softplus(MARGIN-z).mean()
        both = (z > 0).all(-1)
        receipt = dict(pairs=len(links), directions=z.numel(), margin=MARGIN,
                       both_outrank=int(both.sum()), directions_outrank=int((z>0).sum()),
                       both_at_margin=int((z>=MARGIN).all(-1).sum()),
                       directions_at_margin=int((z>=MARGIN).sum()),
                       average_margin=float(z.detach().mean()),
                       minimum_margin=float(z.detach().min()),
                       paired_margins=z.detach().cpu().tolist())
    else:
        value = logits["initial"].reshape(-1)[:0].sum()
        receipt = dict(pairs=0,directions=0,margin=MARGIN,both_outrank=0,directions_outrank=0,
                       both_at_margin=0,directions_at_margin=0,average_margin=None,
                       minimum_margin=None,paired_margins=[])
    return value,receipt


same_body_goal_contrast_loss = goal_contrast_loss
