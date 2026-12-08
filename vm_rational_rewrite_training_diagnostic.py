"""TRAIN-only synthetic rational-equation proofs; no runtime or held inputs.

Each term [a,b,c,d] means (a*x+b)/(c*x+d). Original denominators
stay in the returned terms, even when a residue cancels. Labels and source
checks below use Fraction offline and are not part of a learned solver.
"""
from fractions import Fraction as F
from itertools import chain
from math import gcd, isqrt, lcm
from random import Random

FAMILIES = (
    'linear', 'two_rational', 'repeated_rational', 'two_irrational',
    'negative_discriminant', 'one_pole_trap', 'both_poles_trap',
    'punctured_identity',
)
ROOTS = tuple(map(F, (-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8))) + (
    F(-3, 2), F(-1, 2), F(1, 2), F(3, 2), F(5, 2), F(7, 2),
)
IRR = (2, 3, 5, 6, 7)


def _poly(q, x):
    c, b, a = q
    return c + x * (b + x * a)


def _factor(r, s):
    return r * s, -(r + s), F(1)


def _target(family, p, q, rng):
    choices = tuple(x for x in ROOTS if x not in (p, q))
    if family == 'linear':
        return -rng.choice(choices), F(1), F(0)
    if family == 'two_rational':
        return _factor(*rng.sample(choices, 2))
    if family == 'repeated_rational':
        r = rng.choice(choices)
        return _factor(r, r)
    if family == 'one_pole_trap':
        return _factor(rng.choice((p, q)), rng.choice(choices))
    if family == 'both_poles_trap':
        return _factor(p, q)
    if family == 'punctured_identity':
        return F(0), F(0), F(0)
    center = F(rng.randrange(-2, 7))
    rad = F(rng.choice(IRR))
    sign = -1 if family == 'two_irrational' else 1
    return center * center + sign * rad, -2 * center, F(1)


def _side(k, residues, poles, rng):
    # An affine numerator adds an integer shift to the constant part.
    terms = []
    for r, p in zip(residues, poles):
        d = r.denominator
        c0 = -d * p
        if abs(c0) > 30 or abs(r.numerator) > 30:
            raise OverflowError('small source coefficient')
        available = [j for j in (-2, -1, 0, 1, 2)
                     if abs(j * d) <= 30 and abs(r.numerator - j * d * p) <= 30]
        j = rng.choice(available)
        terms.append([j * d, r.numerator - j * d * p, d, c0])
        k -= j
    if k.denominator != 1 or abs(k.numerator) > 30:
        raise OverflowError('small constant')
    # Keep a zero constant explicitly so every source has comparable roles.
    return [[0, k.numerator, 0, 1], *terms]


def _permute(terms, rng):
    out = []
    old_pole = next(i for i, (_, _, c, _) in enumerate(terms) if c)
    for i, t in enumerate(terms):
        unit = -1 if i == old_pole else rng.choice((-1, 1))
        factor = 2 if max(map(abs, t)) <= 15 and rng.randrange(2) == 0 else 1
        out.append([v * unit * factor for v in t])
    # Rotation and sign change leave available poles and value unchanged.
    k = rng.randrange(1, len(out))
    return out[k:] + out[:k]


def _eval(terms, x):
    return sum((F(a*x+b, c*x+d) for a, b, c, d in terms), F(0))


def _poles(left, right):
    return tuple(sorted({F(-d, c) for _, _, c, d in chain(left, right) if c}))


def _label(q, poles, left, right):
    c, b, a = q
    if not a and not b:
        return ('identity' if not c else 'none'), [], []
    if not a:
        roots = [-c/b]
    else:
        k = lcm(a.denominator, b.denominator, c.denominator)
        A, B, C = (int(k * v) for v in (a, b, c))
        g = gcd(A, B, C)
        A, B, C = A // g, B // g, C // g
        disc = B*B - 4*A*C
        if disc < 0:
            return 'none', [], []
        z = isqrt(disc)
        if z*z != disc:
            d, n = disc, 1
            for p in range(2, z+1):
                while d % (p*p) == 0:
                    d //= p*p
                    n *= p
            h, w = F(-B, 2*A), abs(F(n, 2*A))
            assert A*(h*h+w*w*d)+B*h+C == 0 and (2*A*h+B)*w == 0
            # A genuinely irrational root cannot equal a rational source pole.
            return 'two_irrational', [[str(h), str(s), d] for s in (-w, w)], []
        roots = sorted({F(-B-z, 2*A), F(-B+z, 2*A)})
    kept, excluded = [], []
    for x in roots:
        if x in poles:
            excluded.append(str(x))
        else:
            assert _eval(left, x) == _eval(right, x)
            kept.append(str(x))
    return ('two' if len(kept) == 2 else 'unique' if kept else 'none'), kept, excluded


def training_rows(seed=619813, parents=64):
    """Return two source variants per group, with 50–80 parents recommended."""
    if type(seed) is not int or type(parents) is not int or not 1 <= parents <= 80:
        raise ValueError('integer seed and 1..80 parents required')
    rng = Random(seed ^ 0xCF128BDA)
    seen = set()
    out = []
    for i in range(parents):
        family = FAMILIES[i % len(FAMILIES)]
        for _ in range(1000):
            p, q = sorted(rng.sample(range(1, 9), 2))
            if q - p < 2:
                continue
            poles = (F(p), F(q))
            coeffs = _target(family, *poles, rng)
            key = poles, coeffs
            if key in seen:
                continue
            residues = (_poly(coeffs, p)/(p-q), _poly(coeffs, q)/(q-p))
            base = tuple(F(rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))) for _ in (p, q))
            k = F(rng.randrange(-3, 4))
            try:
                left = _side(k+coeffs[2], tuple(a+b for a, b in zip(base, residues)), (p,q), rng)
                right = _side(k, base, (p,q), rng)
            except OverflowError:
                continue
            variants = ((left, right), (_permute(left,rng), _permute(right,rng)))
            expected = _label(coeffs, poles, left, right)
            parent = f'rational-rewrite-train-{seed}-{i:03d}'
            for tag, (lft,rgt) in zip('ab', variants):
                assert _poles(lft,rgt) == poles
                assert all(sum(c != 0 for _,_,c,_ in side) == 2 for side in (lft,rgt))
                assert all(abs(v) <= 30 for term in chain(lft,rgt) for v in term)
                # Independent source replay at five non-poles. Both source
                # denominators are accounted for, even if residue is zero.
                for x in map(F, ('-7/3', '-1', '0', '19/11', '31/7')):
                    assert (_eval(lft,x)-_eval(rgt,x))*(x-p)*(x-q) == _poly(coeffs,x)
                assert _label(coeffs,poles,lft,rgt) == expected
                status,answer,excluded = expected
                degree = max((j for j,v in enumerate(coeffs) if v), default=-1)
                out.append(dict(id=parent+'-'+tag,parent=parent,family=family,
                    left=lft,right=rgt,poles=list(map(str,poles)),status=status,answer=answer,
                    excluded_roots=excluded,cleared_coefficients=list(map(str,coeffs)),degree=degree))
            seen.add(key)
            break
        else:
            raise RuntimeError(f'could not materialize train parent {i}: {family}')
    return out
