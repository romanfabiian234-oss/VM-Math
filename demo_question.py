"""Select a diagnostic example that resolves the answer, not unnecessary identity."""
from collections import defaultdict

from affine_slice import rational
from demo_operators import apply


def choose(candidates, choices, target_values, *, objective='answer'):
    """All hypotheses are interpreted under the explicit closed library.

    A candidate question must have defined outcomes for every surviving
    hypothesis. Minimize worst remaining answer ambiguity, then total.
    """
    ops=tuple(candidates)
    if objective not in ('answer','identity') or not ops or len(set(ops))!=len(ops):
        raise ValueError('valid distinct operator hypotheses and objective required')
    if set(ops)-target_values.keys():
        raise ValueError('missing target interpretations')
    if objective=='answer' and len({target_values[t] for t in ops})<=1:
        return None
    if objective=='identity' and len(ops)<=1:
        return None
    score=None
    selected=None
    for real_x,real_y in choices:
        x,y=rational(real_x),rational(real_y)
        buckets=defaultdict(list)
        for op in ops:
            z=apply(op,x,y)
            if z is None:
                break
            buckets[z].append(op)
        else:
            if len(buckets)==1:
                continue
            if objective=='answer':
                vals=[len({target_values[t] for t in v}) for v in buckets.values()]
            else:
                vals=list(map(len,buckets.values()))
            cost=(max(vals),sum(vals),abs(x)+abs(y),x,y)
            if score is None or cost<score:
                score,selected=cost,(x,y)
    return selected
