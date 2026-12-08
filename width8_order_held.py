"""Fixed held-only column-order panel; permutation leaves RHS unchanged."""
from fractions import Fraction as F
from random import Random

FAMILIES = ('signed_band', 'two_hub_mesh', 'near24_rational',
            'dependent_mesh', 'inconsistent_mesh', 'dense_fraction')


def cases():
    out = []
    for n in (7, 8):
        for j, family in enumerate(FAMILIES):
            rng = Random(143209811 + n * 61001 + j * 457)
            a = []
            for r in range(n):
                row = [F(0)] * n
                for c in range(n):
                    if c == r:
                        continue
                    use = (abs(r-c) <= 2 if j == 0 else
                           abs(r-c) <= 1 or c in (1, n-2) if j <= 4 else True)
                    if use:
                        row[c] = F(rng.choice((-7,-4,-2,1,3,5)), rng.choice((2,3,5,7)))
                row[r] = (1 + sum(map(abs, row))) * rng.choice((-1, 1))
                a.append(row)
            x = [rng.choice((-3,-2,-1,1,2,3)) for _ in range(n)]
            a = [row + [sum(c*v for c,v in zip(row,x))] for row in a]
            if j == 2:
                for r,p in enumerate((257,263,269,271,277,281,283,293)[:n]):
                    a[r] = [q * F(40009+r*2, p) for q in a[r]]
            if j in (3,4):
                a[-1] = [2*u - v for u,v in zip(a[0], a[n-2])]
                if j == 4:
                    a[-1][-1] += F(1, 11)
            a = tuple(map(tuple, a))
            p = rng.sample(range(n), n)
            if p == list(range(n)):
                p = p[1:] + p[:1]
            b = tuple(tuple(row[k] for k in p) + (row[-1],) for row in a)
            ident = f'width8-order-v1-{n}-{j+1}'
            out.extend(((ident, family, a), (ident+'-cols', family, b)))
    return out
