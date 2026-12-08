"""Opt-in primitive integer-row scaling using learned unsigned bit transitions."""
import numpy as np

from discrete_fraction_runtime import divide, presence
from discrete_gcd_runtime import execute as gcd
from discrete_rational_runtime import product_bits


class _RowAbort(Exception):
    def __init__(self, status, stage):
        self.status, self.stage = status, stage


def primitive_rows(s, n, d, b, *, max_size=6):
    """Primitive-normalize a bounded signed rational augmented matrix.

    Every completed row is independently atomic. The returned bit registers
    never alias the input. Reject an invalid denominator anywhere before doing
    work; preserve all-zero rows and rows aborted on overflow or arithmetic
    failure. Evidence records lcm and gcd of the reduced-denominator and
    integerized-numerator rows respectively. Counts are actual learned lane
    calls, including multiplication used to check nontrivial exact division.
    """
    if type(max_size) is not int or not 2 <= max_size <= 8:
        raise ValueError("invalid matrix size bound")
    if (not all(isinstance(x, np.ndarray) for x in (s, n, d))
            or n.ndim != 3 or not 2 <= n.shape[0] <= max_size
            or n.shape[1] != n.shape[0]+1 or not 1 <= n.shape[-1] <= 30
            or n.shape != d.shape or n.shape[:2] != s.shape
            or any(x.dtype.kind not in "biu" or np.any((x != 0) & (x != 1))
                   for x in (s, n, d))):
        raise ValueError("expected bounded signed rational bit registers")
    tables, gate, adder, enable = b
    tables.validate()
    for cell, shape, upper in ((gate, (3, 2), 2), (adder, (2, 2, 2), 3),
                               (enable, (2, 2), 1)):
        if (not isinstance(cell, np.ndarray) or cell.shape != shape
                or cell.dtype.kind not in "iu" or np.any((cell < 0) | (cell > upper))):
            raise ValueError("invalid learned arithmetic cells")

    size, cells, width = n.shape
    sign, num, den = (x.copy() for x in (s, n, d))
    rows = []
    counts = dict(gcd=0, divide=0, multiply=0)
    out = dict(status="ok", registers=(sign, num, den), rows=rows,
               counts=counts, changed_rows=0, failure=None)
    invalid = np.argwhere(~presence(d.reshape(-1, width), tables).reshape(size, cells).astype(bool))
    if len(invalid):
        row, lane = map(int, invalid[0])
        out.update(status="zero_denominator", failure=(row, lane))
        return out
    one = np.zeros((1, width), dtype=np.uint8)
    one[:, -1] = 1

    def learned_gcd(a, d, stage):
        counts["gcd"] += len(a)
        common, stat, _ = gcd(a, d, tables)
        if not (stat == 1).all() or not presence(common, tables).all():
            raise _RowAbort("arithmetic_error", stage)
        return common

    def learned_product(a, d, stage):
        counts["multiply"] += len(a)
        product, carry = product_bits(a, d, adder, enable)
        if carry.any():
            raise _RowAbort("arithmetic_error", stage)
        if presence(product[:, :-width], tables).any():
            raise _RowAbort("overflow", stage)
        return product[:, -width:].copy()

    def exact_div(a, d, stage):
        if not presence(d, tables).all():
            raise _RowAbort("arithmetic_error", stage)
        identity = (d == one).all(axis=1)
        result = a.copy()
        if not identity.all():
            ids = ~identity
            counts["divide"] += int(ids.sum())
            value, remainder, stat, _ = divide(a[ids], d[ids], tables, gate)
            if not (stat == 1).all() or presence(remainder, tables).any():
                raise _RowAbort("arithmetic_error", stage)
            try:
                rebuilt = learned_product(value, d[ids], stage)
            except _RowAbort:
                raise _RowAbort("arithmetic_error", stage) from None
            if not np.array_equal(rebuilt, a[ids]):
                raise _RowAbort("arithmetic_error", stage)
            result[ids] = value
        return result

    for row in range(size):
        rec = dict(row=row, status="ok", stage=None, lcm=None, gcd=None, changed=False)
        rows.append(rec)
        a = num[row].astype(np.uint8, copy=True)
        z = den[row].astype(np.uint8, copy=True)
        nz = presence(a, tables).astype(bool)
        if not nz.any():
            rec["status"] = "zero_row"
            continue
        try:
            # Canonicalize zero denominators-of-value to one without treating
            # their irrelevant denominators as constraints in the row LCM.
            z[~nz] = one
            needs = nz & ~(z == one).all(axis=1)
            if needs.any():
                common = learned_gcd(a[needs], z[needs], "reduce_gcd")
                a[needs] = exact_div(a[needs], common, "reduce_numerator")
                z[needs] = exact_div(z[needs], common, "reduce_denominator")
            lcm = one.copy()
            for j in range(cells):
                v = z[j:j+1]
                if np.array_equal(v, one) or np.array_equal(v, lcm):
                    continue
                if np.array_equal(lcm, one):
                    lcm = v.copy()
                    continue
                common = learned_gcd(lcm, v, "lcm_gcd")
                reduced = exact_div(lcm, common, "lcm_divide")
                lcm = learned_product(reduced, v, "lcm_multiply")
            rec["lcm"] = lcm[0].copy()
            factors = exact_div(np.repeat(lcm, int(nz.sum()), axis=0), z[nz], "integerize_divide")
            integers = a.copy()
            scale = ~(factors == one).all(axis=1)
            if scale.any():
                live = np.flatnonzero(nz)[scale]
                integers[live] = learned_product(a[live], factors[scale], "integerize_multiply")

            live = np.flatnonzero(nz)
            common = integers[live[:1]].copy()
            for j in live[1:]:
                if np.array_equal(common, one):
                    break
                candidate = integers[j:j+1]
                if not np.array_equal(common, candidate):
                    common = learned_gcd(common, candidate, "primitive_gcd")
            rec["gcd"] = common[0].copy()
            residue = exact_div(integers, np.repeat(common, cells, axis=0), "primitive_divide")
        except _RowAbort as err:
            rec.update(status=err.status, stage=err.stage)
            continue
        rec["changed"] = not np.array_equal(residue, num[row]) or not (den[row] == one).all()
        num[row], den[row] = residue, np.repeat(one, cells, axis=0)
        out["changed_rows"] += int(rec["changed"])
    return out
