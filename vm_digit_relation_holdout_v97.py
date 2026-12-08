"""Deterministic, evaluation-only decimal-comparison fixtures and recurrence oracle.

Labels: 0 (less), 1 (equal), 2 (greater). Inputs are equal-length ASCII
digit strings, including leading zeroes. This module must not inform fits.
"""

from __future__ import annotations

import random


LT, EQ, GT = 0, 1, 2
EVAL_WIDTHS = (4, 8, 12)
BUCKET_COUNTS = {
    'equal_leading_zero': 100,
    'equal_significant': 100,
    'last_difference': 160,
    'early_conflicting_tail': 160,
    'random_unequal': 80,
}


def reference_transition(state: int, digitA: int, digitB: int) -> int:
    """Return the exact comparison state after the next most-significant digit."""
    if type(state) is not int or state not in (LT, EQ, GT):
        raise ValueError('invalid prior comparator state')
    if any(type(digit) is not int or not 0 <= digit <= 9 for digit in (digitA, digitB)):
        raise ValueError('invalid decimal digit')
    if state == LT or state == GT:
        return state
    return LT if digitA < digitB else GT if digitA > digitB else EQ


def transition_table() -> list[dict]:
    """Complete expected 3×10×10 finite transition table, in canonical order."""
    return [
        {'state': state, 'digitA': a, 'digitB': b,
         'expected': reference_transition(state, a, b)}
        for state in (LT, EQ, GT) for a in range(10) for b in range(10)
    ]


def labels(left: str, right: str) -> tuple[int, int]:
    """Cross-check Python's integer comparison and digit-string comparison."""
    if (
        not isinstance(left, str) or not isinstance(right, str)
        or len(left) != len(right) or not left
        or not all('0' <= d <= '9' for d in left + right)
    ):
        raise ValueError('expected equal nonzero width ASCII digit strings')
    a, b = int(left), int(right)
    int_relation = (a > b) - (a < b) + EQ
    lex_relation = LT if left < right else EQ if left == right else GT
    return int_relation, lex_relation


def holdout(width: int, *, seed: int = 97) -> list[dict]:
    """Generate 600 unique ordered inputs; equal/less/greater each have 200."""
    if type(width) is not int or width not in EVAL_WIDTHS:
        raise ValueError('V97 holdout is defined only at widths 4, 8, and 12')
    if type(seed) is not int:
        raise ValueError('seed must be int')
    rng = random.Random(f'vm-math/v97/decimal/held/{seed}/width/{width}')
    limit = 10 ** width
    tail_lim = limit // 10
    rows: list[dict] = []
    used: set[tuple[str, str]] = set()

    def decimal(value: int, length: int = width) -> str:
        return str(value).zfill(length)

    def append(left: str, right: str, bucket: str) -> None:
        key = (min(left, right), max(left, right))
        if key in used:
            return
        used.add(key)
        a, b = labels(left, right)
        if a != b:
            raise AssertionError('independent comparison oracles disagree')
        identifiers = [f'v97-w{width}-{bucket}-{len(rows)+i:03d}'
                       for i in range(1 if a == EQ else 2)]
        rows.append(dict(id=identifiers[0], width=width, left=left, right=right,
                         label=a, bucket=bucket, mirror_id=identifiers[-1]))
        if a != EQ:
            a_swapped, b_swapped = labels(right, left)
            if a_swapped != b_swapped or a_swapped != 2 - a:
                raise AssertionError('operand-swap invariant failed')
            rows.append(dict(id=identifiers[1], width=width, left=right, right=left,
                             label=a_swapped, bucket=bucket, mirror_id=identifiers[0]))

    for value in rng.sample(range(tail_lim), 100):
        s = decimal(value)
        append(s, s, 'equal_leading_zero')
    for value in rng.sample(range(tail_lim, limit), 100):
        s = decimal(value)
        append(s, s, 'equal_significant')

    def early_conflict(left: str, right: str) -> bool:
        return ((left[0] < right[0] and left[1:] > right[1:])
                or (left[0] > right[0] and left[1:] < right[1:]))

    for bucket in ('last_difference', 'early_conflicting_tail', 'random_unequal'):
        target = len(rows) + BUCKET_COUNTS[bucket]
        # A finite cap prevents any future parameter change from hanging this audit.
        for _attempt in range(10_000):
            if len(rows) == target:
                break
            if bucket == 'last_difference':
                common = decimal(rng.randrange(tail_lim), width - 1)
                a, b = rng.sample(range(10), 2)
                left, right = common + str(a), common + str(b)
            elif bucket == 'early_conflicting_tail':
                mid_a, mid_b = sorted(rng.sample(range(10), 2))
                tail_a, tail_b = sorted(rng.sample(range(tail_lim), 2), reverse=True)
                left = str(mid_a) + decimal(tail_a, width - 1)
                right = str(mid_b) + decimal(tail_b, width - 1)
            else:
                first, second = rng.sample(range(limit), 2)
                left, right = decimal(first), decimal(second)
                if left[:-1] == right[:-1] or early_conflict(left, right):
                    continue
            append(left, right, bucket)
        else:
            raise RuntimeError(f'could not populate held stratum: {bucket}')
    return rows
