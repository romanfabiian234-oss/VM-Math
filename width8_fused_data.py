"""Predeclared 7/8 fused-scratch panels. Rank checks are offline only."""
from fractions import Fraction as F
from random import Random

FAMILIES = ('sparse', 'dense', 'integer_cancel', 'rational_cancel',
            'singular_consistent', 'singular_inconsistent')


def cases(split):
    if split not in ('train', 'held'):
        raise ValueError(split)
    held = split == 'held'
    out = []
    for n in (7, 8):
        for f, family in enumerate(FAMILIES):
            for k in range(1 if held else 2):
                rng = Random((71237191 if held else 10129861) + 1619*n + 31*f + k)
                a = [[F(0)] * n for _ in range(n)]
                for r, row in enumerate(a):
                    for c in range(n):
                        if r != c and (f == 1 or (abs(r-c) == 1) or (r+c)%7 == 2):
                            row[c] = F(rng.choice((-4,-3,1,2)), rng.choice((3,5,7)))
                    row[r] = rng.choice((-1,1)) * (1 + sum(map(abs,row)))
                x = [rng.choice((-2,-1,1,2)) for _ in range(n)]
                if f in (2,3):
                    t = rng.randrange(1600000,1800000) if held else rng.randrange(850000,1050000)
                    l,m = (1,1) if f == 2 else (257,263)
                    a[0][:2] = [F(t,l),F(t-1,l)]
                    a[1][:2] = [F(t+1,m),F(t,m)]
                    for row in a[2:]:
                        row[:2] = [F(0),F(0)]
                    x[:2] = [1,-1]
                a = [row + [sum(c*v for c,v in zip(row,x))] for row in a]
                if f in (4,5):
                    a[-1] = [2*u-v for u,v in zip(a[1],a[2])]
                    if f == 5:
                        a[-1][-1] += F(1,11)
                rng.shuffle(a)
                a = tuple(map(tuple,a))
                ident = f'fused8-v1-{split}-{n}-{f}-{k}'
                out.append((ident, family, a))
                if held:
                    scales = [F(-3,2), F(5,3), F(-2,5), F(7,4)]
                    b = tuple(tuple(q * scales[i%len(scales)] for q in row)
                              for i,row in enumerate(a))
                    out.append((ident+'-scaled', family, b))
    return out


def mechanism():
    """Separate labeled mechanisms, not counted in held generalization."""
    for n,a,b in ((7,2**18+1,2**18+3),(8,2**20+7,2**19+3)):
        for sense in (1,-1):
            for terminal in ('unique','infinite','none'):
                m = [[F(i == j) for j in range(n)] + [F(i+1)] for i in range(n)]
                m[0] = [F(1),F(sense*(b-a),b)] + [F(0)]*(n-2) + [F(1)]
                # x - y*z = sense / b, a narrow final value with a wide product.
                m[1] = [F(1,a),F(sense,a)] + [F(0)]*(n-2) + [F(1,a)]
                if terminal != 'unique':
                    m[-1] = list(m[-2])
                    if terminal == 'none':
                        m[-1][-1] += 1
                yield f'fused-mechanism/{n}/{sense}/{terminal}',terminal,tuple(map(tuple,m))
