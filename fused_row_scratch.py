"""Experimental bounded learned x - y*z; scratch is never a stored register."""
import numpy as np

from discrete_fraction_runtime import compare_lanes, presence, reduce
from discrete_gcd_runtime import subtract_lanes
from discrete_rational_runtime import add_bits
from four_op_register_runtime import magnitudes


def _trim(x):
    active = np.flatnonzero(x.any(axis=0))
    return x[:, active[0]:] if len(active) else x[:, -1:]


def _wide_product(x, y, adder, enable):
    """Multiply unlike bit widths without enlarging the verified reducer."""
    if x.shape[1] < y.shape[1]:
        x, y = y, x
    wa, wb = x.shape[1], y.shape[1]
    value = np.zeros((len(x), wa + wb), dtype=np.uint8)
    overflow = np.zeros(len(x), dtype=np.uint8)
    for j in range(wb):
        digit = enable[x, y[:, -1-j, None]]
        shifted = np.zeros_like(value)
        shifted[:, wb-j:wa+wb-j] = digit
        value, c = add_bits(value, shifted, adder)
        overflow |= c
    return value, overflow


def _pad(x, w):
    return np.pad(x, ((0, 0), (w-x.shape[1], 0)))


def fused_subtract(s, n, d, backend, routes, *, scratch_cap=36):
    """Return per-lane exact output or a refusal, without a scalar oracle.

    Input lanes are [x,y,z]. Scratch constrains the canonical product y*z;
    the final value still must fit the original register width. Up to 64
    bits are allowed internally for cross terms and reduction, not writes.
    The result exposes actual costs for comparing to standard execution.
    """
    if not all(isinstance(x, np.ndarray) for x in (s, n, d, routes)):
        raise ValueError("bit arrays required")
    if (n.ndim != 3 or n.shape[1] != 3 or n.shape != d.shape or s.shape != n.shape[:2]
            or not 1 <= len(n) <= 256 or not 1 <= n.shape[-1] <= 30
            or type(scratch_cap) is not int or not n.shape[-1] <= scratch_cap <= 60
            or routes.shape != (4, 2, 2) or routes.dtype.kind not in "iu"
            or np.any((routes < 0) | (routes > 3))
            or any(x.dtype.kind not in "biu" or np.any((x != 0) & (x != 1)) for x in (s,n,d))):
        raise ValueError("invalid scratch or learned operand contract")
    tables, gate, adder, enable = backend
    tables.validate()
    for a, shape, hi in ((gate,(3,2),2),(adder,(2,2,2),3),(enable,(2,2),1)):
        if a.shape != shape or a.dtype.kind not in "iu" or np.any((a < 0) | (a > hi)):
            raise ValueError("invalid learned cells")
    s, n, d = (x.astype(np.uint8, copy=False) for x in (s,n,d))
    m, _, w = n.shape
    status = np.ones(m, dtype=np.int8)
    status[~presence(d.reshape(-1,w), tables).reshape(m,3).all(axis=1)] = -1
    a = np.zeros((m,w), dtype=np.uint8)
    b = a.copy()
    sign = np.zeros(m, dtype=np.uint8)
    costs = dict(multiply=0, scratch_subtract=0, wide_bit_products=0)
    selected = np.flatnonzero(status == 1)
    if not len(selected):
        return (sign,a,b), status, costs

    sl = s[selected] * presence(n[selected].reshape(-1,w),tables).reshape(-1,3)
    q = routes[2,sl[:,1],sl[:,2]]
    negative, pn, pd, valid = magnitudes(n[selected,1],d[selected,1],n[selected,2],d[selected,2],q,backend)
    ps = (adder[sl[:,1], np.where(q<2,negative,sl[:,2]),0]&1)*presence(pn,tables)
    costs["multiply"] += len(selected)
    for k,j in enumerate(selected):
        if valid[k] != 1 or q[k] != 2:
            status[j] = -4
            continue
        if presence(pn[k:k+1,:-scratch_cap],tables).any() or presence(pd[k:k+1,:-scratch_cap],tables).any():
            status[j] = -3
            continue
        a0,b0,a1,b1 = map(_trim,(n[j:j+1,0],d[j:j+1,0],pn[k:k+1],pd[k:k+1]))
        # An extra cross-term bit is needed only when adding magnitudes.
        r = int(routes[1,sl[k,0],ps[k]])
        if r not in (0,1):
            status[j] = -4
            continue
        cross_width = max(a0.shape[1]+b1.shape[1],a1.shape[1]+b0.shape[1]) + int(r == 0)
        ww = max(cross_width,b0.shape[1]+b1.shape[1])
        if ww > 64:
            status[j] = -6
            continue
        l, e1 = _wide_product(a0,b1,adder,enable)
        h, e2 = _wide_product(a1,b0,adder,enable)
        den, e3 = _wide_product(b0,b1,adder,enable)
        l, h, den = (_pad(x,ww) for x in (l,h,den))
        reverse = int(compare_lanes(l,h,tables)[0] == 0)
        if r == 1:
            top, e4 = subtract_lanes(*( (h,l) if reverse else (l,h)),tables.sub)
        else:
            top, e4 = add_bits(l,h,adder)
        num, den, accepted, _ = reduce(top,den,tables,gate)
        costs["scratch_subtract"] += 1
        costs["wide_bit_products"] += 3
        if (e1|e2|e3|e4).any() or not accepted[0] == 1:
            status[j] = -4
            continue
        if ww > w and (presence(num[:,:-w],tables)|presence(den[:,:-w],tables)).any():
            status[j] = -3
            continue
        num, den = (_pad(x,w) if ww < w else x[:,-w:] for x in (num,den))
        a[j], b[j] = num[0], den[0]
        sign[j] = (adder[sl[k,0],int(r==1 and reverse),0]&1)*presence(num,tables)[0]
    return (sign,a,b), status, costs
