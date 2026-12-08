"""Offline exact verification of one emitted bounded Gauss–Jordan pivot path.

This module is not used in inference. A bounded refusal proves only that the
recorded path exceeded the declared width, not that the system is unsolvable
or that all alternate paths would overflow.
"""
from fractions import Fraction
from itertools import zip_longest
from operator import index


class Invalid(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Invalid(message)


def integer(x):
    need(not isinstance(x, bool) and type(x).__name__ != "bool_", "boolean used as integer")
    return index(x)


def sequence(x, cap, label):
    need(isinstance(x, (list, tuple)) and len(x) <= cap, f"malformed {label}")
    return x


def bits(a, width):
    need(len(a) == width, "bad bit width")
    out = 0
    for b in a:
        j = index(b)
        need(j in (0, 1), "invalid bit")
        out = (out << 1) | j
    return out


def scalar(s, a, b, w, *, canon=False, allow_zero_den=False):
    ss = index(s)
    need(ss in (0, 1), "bad sign bit")
    n, d = bits(a, w), bits(b, w)
    if not d:
        need(allow_zero_den, "zero denominator in emitted state")
        return None
    need(n or not ss or not canon, "negative zero in emitted state")
    return Fraction(-n if ss else n, d)


def snapshot(triple, shape, width=None, *, incoming=False):
    s, n, d = sequence(triple, 3, "register snapshot")
    # Shapes are checked before traversing potentially malformed arrays.
    g = tuple(s.shape)
    h = tuple(n.shape)
    need(g == shape and len(h) == len(g)+1 and h[:-1] == g and tuple(d.shape) == h, "bad snapshot shape")
    w = h[-1]
    need(1 <= w <= 30 and (width is None or width == w), "bad snapshot width")
    def vec(x, y, z):
        return tuple(scalar(a, b, c, w, canon=not incoming, allow_zero_den=incoming)
                     for a, b, c in zip(x, y, z, strict=True))
    return (vec(s, n, d) if len(g) == 1 else
            tuple(vec(*row) for row in zip(s, n, d, strict=True))), w


def parse_source(source, *, max_size=6):
    if isinstance(source, (tuple, list)) and len(source) == 3 and hasattr(source[0], "shape"):
        g = tuple(source[0].shape)
        need(len(g) == 2 and 2 <= g[0] <= max_size and g[1] == g[0]+1, "invalid source shape")
        return snapshot(source, g, incoming=True)
    n = len(sequence(source, max_size, "source"))
    need(2 <= n, "invalid source size")
    out = []
    for row in source:
        need(len(sequence(row, max_size+1, "source row")) == n+1, "invalid source row")
        rr = []
        for q in row:
            need(isinstance(q, (int, Fraction, str)) and not isinstance(q, bool), "source is not exact")
            if isinstance(q, str):
                need(len(q) <= 32, "source literal too long")
            v = Fraction(q)
            need(fits(v, 30), "source exceeds maximum bound")
            rr.append(v)
        out.append(tuple(rr))
    return tuple(out), None


def fits(q, width):
    return abs(q.numerator).bit_length() <= width and q.denominator.bit_length() <= width


def verify(source, result, *, max_size=6):
    """Return a diagnostic, exact replay certificate, or bounded-refusal certificate.

    Source accepts an exact augmented matrix of ints/Fractions/rational strings
    or the original tuple of packed NumPy sign/numerator/denominator registers.
    Explicitly set max_size=7 or 8 to verify a larger system; the default
    envelope remains 2–6 variables and the bit-width bound remains 30.
    The gauss record and arithmetic streams must be complete and in order.
    Optional early promotions widen at the start of their named operation;
    unlike a reactive promotion, they need not be justified by an overflow.
    Result status is checked, not used as an oracle for constructing a path.
    """
    try:
        need(type(max_size) is int and 2 <= max_size <= 8, "invalid verifier size cap")
        return _verify(source, result, max_size=max_size)
    except (Invalid, ArithmeticError, TypeError, ValueError, KeyError, IndexError, AttributeError) as e:
        return dict(ok=False, certificate=None, diagnostic=str(e) or type(e).__name__)


def _verify(source, result, *, max_size=6):
    initial, packed_width = parse_source(source, max_size=max_size)
    size = len(initial)
    shape = size, size+1
    a = [list(row) for row in initial]
    need(isinstance(result, dict), "result must be a dictionary")
    final_width = integer(result["width"])
    pivots = sequence(result["pivots"], size, "pivot journal")
    records = sequence(result["records"], size*(size+1), "state journal")
    arithmetic = sequence(result["arithmetic"], size*size+1, "arithmetic journal")
    promotions = sequence(result["promotions"], 1, "promotions")
    early = sequence(result.get("early_promotions", ()), 1, "early promotions")
    need(len(promotions)+len(early) <= 1, "multiple width decisions")
    decisions = promotions or early
    if decisions:
        choice = sequence(decisions[0], 5, "width decision")
        need(len(choice) == 5, "wrong width decision shape")
        col, stage, row, lo, hi = choice
        need(0 <= integer(col) < size and 0 <= integer(row) < size
             and stage in ("normalize", "eliminate"), "bad width decision coordinates")
        width = integer(lo)
        need(width < integer(hi) == final_width, "bad width decision bounds")
    else:
        width = final_width
    need(1 <= width <= final_width <= 30 and packed_width in (None, width), "inconsistent widths")
    need(all(q is None or fits(q, width) for row in a for q in row), "literal exceeds input width")
    ri = ai = pi = wi = ei = 0
    columns = []

    def compare_state(value):
        mat, _ = snapshot(value, shape, width)
        need(mat == tuple(map(tuple, a)), "state differs from exact row replay")

    def emit(col, stage, row):
        nonlocal ri
        need(ri < len(records), f"missing state for {stage} {col}:{row}")
        c, k, i, z = records[ri]
        need((c, k, i) == (col, stage, row), "wrong state journal coordinate")
        compare_state(z)
        ri += 1

    def complete():
        need((ri, ai, pi, wi, ei) ==
             (len(records), len(arithmetic), len(pivots), len(promotions), len(early)),
             "unexpected journal suffix")
        need(width == final_width, "final width mismatch")
        need(tuple(result["pivot_columns"]) == tuple(columns), "pivot columns differ")

    def refusal(status, where):
        need(result["status"] == status and tuple(result["failure"]) == where, "inconsistent refusal location")
        for k in ("final", "rank", "augmented_rank", "free_columns", "free_variables",
                  "witness", "contradiction", "solution"):
            need(result.get(k) is None, f"refusal leaks {k}")
        complete()
        return dict(ok=True, certificate="bounded_refusal" if status == "overflow" else "invalid_input_refusal",
                    diagnostic="verified overflow on this path only" if status == "overflow" else "invalid input rejected",
                    final_status=status)

    def step(col, stage, row, values):
        nonlocal ai, wi, ei, width
        if ei < len(early) and tuple(early[ei][:3]) == (col, stage, row):
            _, _, _, lo, hi = early[ei]
            need(integer(lo) == width and width < integer(hi) == final_width,
                 "invalid early promotion")
            # All live registers were already verified in the old width.
            # Left-padding the unsigned magnitudes/denominators with zero
            # preserves their exact rational values (and leaves signs alone).
            # Subsequent arithmetic traces and snapshots must use the new width.
            need(all(fits(q, width) for line in a for q in line),
                 "early promotion would extend an invalid live register")
            width = integer(hi)
            ei += 1
        while True:
            need(ai < len(arithmetic), f"missing arithmetic for {stage} {col}:{row}")
            c, k, i, codes, stages, entries = arithmetic[ai]
            ai += 1
            need((c, k, i) == (col, stage, row), "wrong arithmetic journal coordinate")
            need(len(codes) == len(stages) == size+1, "wrong arithmetic lane count")
            expected = [next((j for j, z in enumerate(path) if not fits(z, width)), -1) for path in values]
            need(tuple(map(integer, stages)) == tuple(expected), "arithmetic failure not established by exact width check")
            need(tuple(map(integer, codes)) == tuple(1 if j == -1 else -3 for j in expected),
                 "arithmetic status not established by exact replay")
            possible = [(j, [k for k, stop in enumerate(expected) if stop == -1 or stop > j])
                        for j in range(len(values[0])) if j == 0 or any(stop == -1 or stop >= j for stop in expected)]
            for entry, ideal in zip_longest(sequence(entries, 2, "primitive trace"), possible):
                need(entry is not None and ideal is not None, "primitive trace length mismatch")
                j, lanes, nums, dens, sign, routes = entry
                need((j, list(map(integer, lanes))) == ideal, "primitive lane/order mismatch")
                need(len(nums) == len(dens) == len(sign) == len(routes) == len(lanes), "primitive write shape mismatch")
                for lane, u, v, s, route in zip(lanes, nums, dens, sign, routes, strict=True):
                    need(0 <= integer(route) <= 3, "invalid route enum")
                    need(scalar(s, u, v, width, canon=True) == values[lane][j], "primitive value differs")
            if all(j == -1 for j in expected):
                a[row] = [v[-1] for v in values]
                emit(col, stage, row)
                return None
            if wi < len(promotions) and tuple(promotions[wi][:3]) == (col, stage, row):
                _, _, _, lo, hi = promotions[wi]
                need(integer(lo) == width and width < integer(hi) == final_width, "invalid promotion")
                width = integer(hi)
                wi += 1
                continue
            lane = next(i for i, j in enumerate(expected) if j != -1)
            return refusal("overflow", (col, stage, row, lane, expected[lane]))

    for i, rw in enumerate(a):
        if None in rw:
            return refusal("zero_denominator", (None, "input", i, rw.index(None)))

    for c in range(size):
        rk = len(columns)
        eligible = {i for i in range(rk, size) if a[i][c]}
        need(pi < len(pivots), "missing pivot decision")
        tag, j = pivots[pi]
        pi += 1
        j = integer(j)
        need(integer(tag) == c, "out-of-order pivot")
        if not eligible:
            need(j == -1, "pivot selected in empty column")
            continue
        need(j in eligible, "ineligible pivot row or unjustified pivot refusal")
        if j != rk:
            a[rk], a[j] = a[j], a[rk]
            emit(c, "swap", j)
        k = a[rk][c]
        if k != 1:
            stopped = step(c, "normalize", rk, [(q/k,) for q in a[rk]])
            if stopped:
                return stopped
        for i in range(size):
            d = a[i][c]
            if i == rk or not d:
                continue
            stopped = step(c, "eliminate", i, [(d*y, x-d*y) for x, y in zip(a[i], a[rk], strict=True)])
            if stopped:
                return stopped
        columns.append(c)

    complete()
    rank = len(columns)
    for r, c in enumerate(columns):
        need(a[r][c] == 1 and not any(a[r][:c]) and sum(bool(z[c]) for z in a) == 1, "not in RREF")
    need(not any(q for row in a[rank:] for q in row[:-1]), "nonzero coefficient in residual row")
    witness = next((i for i, row in enumerate(a) if row[-1] and not any(row[:-1])), None)
    free = tuple(i for i in range(size) if i not in columns)
    status = "none" if witness is not None else "unique" if not free else "infinite"
    need(result["status"] == status and result["failure"] is None, "wrong mathematical status")
    compare_state(result["final"])
    need(integer(result["rank"]) == rank and integer(result["augmented_rank"]) == rank+(witness is not None), "wrong ranks")
    need(tuple(result["free_columns"]) == free and tuple(result["free_variables"]) == free, "wrong free columns")
    need(result["witness"] == witness, "wrong contradiction witness")
    if witness is not None:
        wr, _ = snapshot(result["contradiction"], (size+1,), width)
        need(wr == tuple(a[witness]), "wrong contradiction row")
        need(result.get("solution") is None, "inconsistent system claims a solution")
    else:
        need(result["contradiction"] is None, "spurious contradiction row")
        sol = [Fraction(0)]*size
        for i, c in enumerate(columns):
            sol[c] = a[i][-1]
        need(all(sum(q*x for q, x in zip(row[:-1], sol, strict=True)) == row[-1] for row in initial),
             "reported affine solution failed substitution")
        if result.get("solution") is not None:
            need(status == "unique" and tuple(result["solution"]) == tuple(sol), "wrong explicit solution")
    return dict(ok=True, certificate="exact_replay", diagnostic="verified pivot path and result", final_status=status)
