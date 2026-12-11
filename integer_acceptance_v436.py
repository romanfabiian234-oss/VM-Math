"""Exact arithmetic for a stated percent-change relation in a nonnegative integer domain.

Not a parser: only use threshold/rounded semantics when source facts warrant it.
Rounding uses explicit half-up bins with upper endpoints excluded.
"""
from fractions import Fraction as F
from math import ceil

def count_range(known, change, *, known_is_before, relation, step=None):
    if type(known) is not int or known <= 0:
        raise ValueError("positive integer known count required")
    if type(known_is_before) is not bool:
        raise ValueError("unknown reference role")
    factor = 1 + F(change)
    if factor <= 0:
        raise ValueError("positive retained share required")
    if relation == 'exact':
        value = known * factor if known_is_before else known / factor
        return (int(value), int(value)) if value.denominator == 1 else None
    if relation == 'at_least':
        if not known_is_before:
            raise ValueError("inverse threshold is outside supported contract")
        return ceil(known * factor), None
    if relation != 'rounded' or step is None or F(step) <= 0:
        raise ValueError("rounding requires explicit positive step")
    delta = F(step) / 2
    lo, hi = factor - delta, factor + delta
    if lo <= 0:
        raise ValueError("nonpositive lower boundary outside supported contract")
    if known_is_before:
        start, stop = ceil(lo * known), ceil(hi * known) - 1
    else:
        start, stop = int(known / hi) + 1, int(known / lo)
    return None if stop < start else (start, stop)
