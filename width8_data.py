"""Fresh exact 7/8 sizing panel; inspect answers only offline."""
from fractions import Fraction as Q
from random import Random


def cases():
    out = []
    families = ('fraction_sparse', 'fraction_dense', 'near_27', 'near_29',
                'beyond_36', 'beyond_37', 'singular_consistent', 'singular_inconsistent')
    chains = ((101, 103, 107, 109), (137, 139, 149, 151),
              (487, 491, 499, 503), (509, 521, 523, 541))
    for n in (7, 8):
        for i, family in enumerate(families):
            rng = Random(82372693 + 1009*n + 41*i)
            a = [[Q(0) for _ in range(n+1)] for _ in range(n)]
            for j in range(n):
                a[j][j] = Q(rng.choice((-1, 1))*rng.randrange(2,13), rng.randrange(1,7))
                a[j][-1] = Q(rng.randrange(-21,22), rng.randrange(1,6))
                for k in range(j+1,n):
                    if i == 1 or (i not in (2,3,4,5) and rng.randrange(4) == 0):
                        a[j][k] = Q(rng.choice((-5,-3,-1,2,4,7)), rng.randrange(1,6))
            if 2 <= i <= 5:
                off = n - 4
                for j,p in enumerate(chains[i-2], off):
                    a[j][j], a[j][-1] = Q(p), Q(int(j == n-1))
                    if j+1 < n:
                        a[j][j+1] = Q(-1)
                if i in (2,3):
                    p = chains[i-2][0]
                    target = 1 << (22 + (i-2))
                    a[off] = [q*((target+p-1)//p) for q in a[off]]
                cols = list(range(n))
                rng.shuffle(cols)
                a = [[*(row[k] for k in cols), row[-1]] for row in a]
            if i >= 6:
                a[-1] = [2*q for q in a[1]]
                if i == 7:
                    a[-1][-1] += 1
            if i == 1:
                x = [(-1)**k*(k+1) for k in range(n)]
                for row in a:
                    row[-1] = sum((c*z for c,z in zip(row,x)),Q(0))
                for j in reversed(range(1,n)):
                    for k in range(j):
                        a[j] = [v + (-1)**(j+k)*u for v,u in zip(a[j],a[k])]
            rng.shuffle(a)
            parent = tuple(tuple(row) for row in a)
            order = list(range(n))
            rng.shuffle(order)
            if order == list(range(n)):
                order = order[1:] + order[:1]
            ident = f'width8-{n}-{i:02d}'
            out.extend(((ident, family, parent),
                        (ident+'-perm', family, tuple(parent[k] for k in order))))
    return out
