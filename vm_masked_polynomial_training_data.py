"""Deterministic synthetic training data, independent of all held fixtures.

The exhaustive Fraction enumerator is offline label generation only, not model
inference. Ordered trees put repeated x adjacent or contain a constant-only
subtree. Observation values deliberately use a different numerical regime from
small-integer evaluation. No paths, fixture readers, or model dependencies.
"""
from collections import defaultdict
from fractions import Fraction as F
from random import Random

_CHOICES = ('+', '-', '*')
_MAX_WIDTH = 24
_FAMILIES = {
    2: (
        ('paired_x_left', (('x', 'x'), 'n')),
        ('paired_x_right', ('n', ('x', 'x'))),
        ('constant_pair_left', (('n', 'n'), 'x')),
        ('constant_pair_right', ('x', ('n', 'n'))),
    ),
    3: (
        ('x_pair_linear_tail', (('x', 'x'), ('n', 'x'))),
        ('x_pair_rational_tail', (('n', 'x'), ('x', 'x'))),
        ('deep_left_constant', ((('n', 'n'), 'x'), 'x')),
        ('deep_right_constant', ('x', ('x', ('n', 'n')))),
        ('centered_constant_pair', ('x', (('n', 'n'), 'x'))),
    ),
    4: (
        ('constant_pair_then_square', ((('n', 'n'), 'n'), ('x', 'x'))),
        ('square_then_constant_pair', (('x', 'x'), ('n', ('n', 'n')))),
        ('cubic_block_left', ((('x', 'x'), 'x'), ('n', 'n'))),
        ('cubic_block_right', (('n', 'n'), ('x', ('x', 'x')))),
        ('trailing_independent_constant', ((('x', 'x'), ('x', 'n')), 'n')),
        ('leading_independent_constant', ('n', (('n', 'x'), ('x', 'x')))),
    ),
}
_LITERALS = (12, 13, 14, 16, 18, 20, 23, 25, 27, 30)
_NEUTRALS = (0, 1)
_INT_X = tuple(map(F, (-11, -9, -8, -7, -6, 6, 7, 8, 9, 11)))
_FRAC_X = tuple(F(s * n, d) for n, d in ((17, 13), (11, 7), (7, 5), (13, 8), (19, 11))
                for s in (-1, 1))


def _materialize(shape, rng):
    if shape == 'n':
        return rng.choice(_NEUTRALS if rng.randrange(7) == 0 else _LITERALS)
    if shape == 'x':
        return shape
    return tuple(_materialize(c, rng) for c in shape)


def _render(tree, offset=0):
    if not isinstance(tree, tuple):
        return str(tree), offset
    left, slot = _render(tree[0], offset)
    right, end = _render(tree[1], slot + 1)
    return f'({left} @{slot} {right})', end


def _fit(q):
    return max(abs(q.numerator).bit_length(), q.denominator.bit_length()) <= _MAX_WIDTH


def _enumerate(tree, xs):
    """Return every infix operator tuple and exact observation vector."""
    if not isinstance(tree, tuple):
        return [((), xs if tree == 'x' else (F(tree),) * len(xs))]
    left = _enumerate(tree[0], xs)
    right = _enumerate(tree[1], xs)
    rows = []
    for ltrace, lval in left:
        for rtrace, rval in right:
            for op in _CHOICES:
                if op == '+':
                    ys = tuple(a + b for a, b in zip(lval, rval))
                elif op == '-':
                    ys = tuple(a - b for a, b in zip(lval, rval))
                else:
                    ys = tuple(a * b for a, b in zip(lval, rval))
                if not all(map(_fit, ys)):
                    raise OverflowError('some exact operator path exceeds width')
                rows.append((ltrace + (op,) + rtrace, ys))
    return rows


def training_rows(seed, count=768):
    """Return up to 1,000 bounded training rows with full exact label sets.

    Family, mask count and candidate numeric distribution are chosen before
    enumerating; mild contradictory cases alter just one observation. All
    output classes share the generator and widths.
    """
    if type(seed) is not int or type(count) is not int or not 1 <= count <= 1000:
        raise ValueError('seed must be an int and count must be in [1, 1000]')
    rng = Random(seed ^ 0xA4BAE8D7)
    rows = []
    seen = set()
    for i in range(count):
        # Balanced depth across statuses; 70% unique, 20% ambiguous, 10% none.
        goal = ('unique', 'unique', 'ambiguous', 'unique', 'unique', 'none',
                'unique', 'ambiguous', 'unique', 'unique')[i % 10]
        masks = 2 + i % 3
        for _ in range(500):
            family, shape = rng.choice(_FAMILIES[masks])
            tree = _materialize(shape, rng)
            skeleton, k = _render(tree)
            assert masks == k
            pool = (_INT_X + _FRAC_X) if rng.randrange(3) == 0 else _INT_X
            xs = tuple(rng.sample(pool, rng.choice((2, 3, 3, 4))))
            try:
                assignments = _enumerate(tree, xs)
            except OverflowError:
                continue
            assert len(assignments) == len(_CHOICES) ** masks
            groups = defaultdict(list)
            for code, ys in assignments:
                groups[ys].append(code)
            if goal == 'none':
                ys = list(rng.choice(tuple(groups)))
                j = rng.randrange(len(ys))
                ys[j] += rng.choice((-1, 1, F(-1, 3), F(1, 3)))
                ys = tuple(ys)
                if ys in groups or not all(map(_fit, ys)):
                    continue
                answers = []
            else:
                eligible = [v for v, codes in groups.items()
                            if (len(codes) == 1) == (goal == 'unique')]
                if not eligible:
                    continue
                ys = rng.choice(eligible)
                answers = sorted(groups[ys], key=lambda code: tuple(_CHOICES.index(c) for c in code))
            key = skeleton, tuple(sorted(zip(xs, ys)))
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(id=f'poly-masked-train-{seed}-{i:04d}', family=family,
                             skeleton=skeleton, choices=list(_CHOICES),
                             observations=[dict(x=str(x), y=str(y)) for x, y in zip(xs, ys)],
                             status=goal, answers=list(map(list, answers))))
            break
        else:
            raise RuntimeError(f'could not materialize training row {i} ({goal}, {masks} masks)')
    return rows
