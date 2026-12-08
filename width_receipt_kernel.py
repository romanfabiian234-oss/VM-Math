"""Opt-in retained learned arithmetic receipts for bounded Gauss row programs."""
import numpy as np

from adaptive_system_width import pad
from discrete_fraction_runtime import presence
from four_op_register_runtime import execute, magnitudes


PLANS = {((3, 0, 1),): 2, ((2, 1, 2), (1, 0, 3)): 3}


def execute_receipt(s, n, d, program, backend, routes, *, cap=30, scratch_cap=None):
    """Run a known row program; resume at cap without recomputing its receipts.

    Trace format matches execute's effective pass. Narrow evidence is retained
    separately. Width is the effective pass width (not a row storage decision).
    A failed lane has zero output as in execute; consumers must not commit a
    partially failed row. Exceeding cap is failure even at an intermediate step.
    Attempted lanes counts planned operations reached, including failed guards
    at a stage but excluding rejection of an initial denominator. Reused
    counts narrow magnitude evaluations retained in lieu of a full cap pass.
    Optional scratch_cap admits only known eliminate lanes whose product
    alone overflows at cap. Their separate scratch metadata does not rewrite
    any ordinary trace or claim a stored wide product.
    """
    if not all(isinstance(x, np.ndarray) for x in (s, n, d, routes)):
        raise ValueError("expected bit arrays and learned routes")
    if n.ndim != 3 or n.shape != d.shape or n.shape[:2] != s.shape:
        raise ValueError("invalid operand lane shapes")
    lanes, inputs, width = n.shape
    plan = np.asarray(program)
    if plan.ndim == 2 and plan.shape[1:] == (3,):
        common = plan
        plan = np.broadcast_to(plan, (lanes, *plan.shape))
    elif plan.ndim == 3 and plan.shape[0] == lanes and lanes and plan.shape[-1] == 3:
        common = plan[0]
        if not np.all(plan == common):
            raise ValueError("unaligned row program")
    else:
        raise ValueError("invalid row program")
    if not (1 <= lanes <= 4096 and 1 <= width <= 30 and type(cap) is int and width <= cap <= 30
            and plan.dtype.kind in "iu" and inputs == PLANS.get(tuple(map(tuple, common)))
            and all(x.dtype.kind in "biu" and not np.any((x != 0) & (x != 1)) for x in (s, n, d))
            and routes.shape == (4, 2, 2) and routes.dtype.kind in "iu"
            and not np.any((routes < 0) | (routes > 3))):
        raise ValueError("unsupported plan, precision, bits, or learned routes")
    tables, _, adder, _ = backend
    if scratch_cap is not None and (type(scratch_cap) is not int or not cap <= scratch_cap <= 60):
        raise ValueError("invalid fused scratch cap")
    tables.validate()
    routes = routes.astype(np.uint8, copy=False)
    k = len(common)
    a = np.zeros((lanes, inputs+k, width), dtype=np.uint8)
    b = np.zeros_like(a)
    sign = np.zeros((lanes, inputs+k), dtype=np.uint8)
    a[:, :inputs], b[:, :inputs] = n, d
    sign[:, :inputs] = s * presence(a[:, :inputs].reshape(-1, width), tables).reshape(lanes, inputs)
    codes = np.where(presence(b[:, :inputs].reshape(-1, width), tables).reshape(lanes, inputs).all(1),
                     1, -1).astype(np.int8)
    stages = np.full(lanes, -1, dtype=np.int16)
    attempted = 0
    evaluated = 0
    receipts = {}

    def step(j, live, w, remember):
        nonlocal attempted, evaluated
        attempted += len(live)
        opcode, lhs, rhs = common[j]
        if opcode == 3:
            zero = presence(a[live, rhs], tables) == 0
            codes[live[zero]] = -5
            stages[live[zero]] = j
            live = live[~zero]
        if not len(live):
            return None
        ls, rs = sign[live, lhs], sign[live, rhs]
        route = routes[opcode, ls, rs]
        neg, top, den, stat = magnitudes(a[live, lhs], b[live, lhs], a[live, rhs], b[live, rhs],
                                         route, backend)
        evaluated += len(live)
        sg = (adder[ls, np.where(route < 2, neg, rs), 0] & 1) * presence(top, tables)
        over = (presence(top[:, :-w], tables) | presence(den[:, :-w], tables)) != 0
        good = (stat == 1) & ~over
        bad = live[~good]
        codes[bad] = np.where(stat[~good] != 1, -4, -3)
        stages[bad] = j
        stored = live[good]
        a[stored, inputs+j] = top[good, -w:]
        b[stored, inputs+j] = den[good, -w:]
        sign[stored, inputs+j] = sg[good]
        if remember:
            overflow = (stat == 1) & over
            if overflow.any():
                receipts[j] = (live[overflow], top[overflow], den[overflow], sg[overflow], route[overflow])
        return (j, stored, a[stored, inputs+j].copy(), b[stored, inputs+j].copy(),
                sign[stored, inputs+j].copy(), route[good])

    narrow_trace = []
    for j in range(k):
        live = np.flatnonzero(codes == 1)
        if not len(live):
            break
        written = step(j, live, width, remember=True)
        if written is not None:
            narrow_trace.append(written)
    narrow_codes, narrow_stages = codes.copy(), stages.copy()

    def current(w, trace, reused, fallback=None):
        ok = codes == 1
        value = (sign[:, -1] * ok, np.where(ok[:, None], a[:, -1], 0),
                 np.where(ok[:, None], b[:, -1], 0))
        out = dict(value=value, codes=codes, stages=stages, width=w, attempted_lanes=attempted,
                   reused=reused, trace=trace, fallback=fallback,
                   narrow_codes=narrow_codes, narrow_stages=narrow_stages, narrow_trace=narrow_trace)
        if scratch_cap is None or w != cap or k != 2 or np.any((codes != 1) & (codes != -3)):
            return out
        eligible = np.flatnonzero((codes == -3) & (stages == 0))
        if not len(eligible):
            return out
        from fused_row_scratch import fused_subtract
        source_n, source_d = pad(n[eligible], w), pad(d[eligible], w)
        parts = [fused_subtract(s[batch], source_n[i:i+256], source_d[i:i+256],
                                backend, routes, scratch_cap=scratch_cap)
                 for i in range(0, len(eligible), 256)
                 for batch in (eligible[i:i+256],)]
        recovered = tuple(np.concatenate(x, axis=0) for x in zip(*(q[0] for q in parts)))
        sc = np.concatenate([q[1] for q in parts])
        costs = {key: sum(q[2][key] for q in parts) for key in parts[0][2]}
        accepted = sc == 1
        combined_codes, combined_stages = codes.copy(), stages.copy()
        combined_codes[eligible[accepted]] = 1
        combined_stages[eligible[accepted]] = -1
        for whole, part in zip(value, recovered, strict=True):
            whole[eligible[accepted]] = part[accepted]
        out.update(codes=combined_codes, stages=combined_stages,
                   ordinary_codes=codes, ordinary_stages=stages,
                   scratch=dict(register_width=w, scratch_cap=scratch_cap, lanes=eligible,
                                codes=sc, value=recovered, costs=costs))
        return out

    def fallback(w, reason):
        # In unsupported/error paths report the existing runtime, not a partial emulation.
        repad = (n, d) if w == width else (pad(n, w), pad(d, w))
        ss, nn, dd, cc, ff, tt = execute(s, *repad, plan, backend, routes, trace=True)
        total = sum(len(ids) for _, ids, *_ in tt) + int((ff >= 0).sum())
        return dict(value=(ss, nn, dd), codes=cc, stages=ff, width=w, attempted_lanes=attempted+total,
                    reused=0, trace=tt, fallback=reason,
                    narrow_codes=narrow_codes, narrow_stages=narrow_stages, narrow_trace=narrow_trace)

    if np.any((codes != 1) & (codes != -3)):
        return fallback(width, "nonwidth_narrow")
    if width == cap or not np.any(codes == -3):
        return current(width, narrow_trace, 0)

    a, b = pad(a, cap), pad(b, cap)
    retained = evaluated
    prior = {event[0]: event for event in narrow_trace}
    trace = []
    for j in range(k):
        # A failed narrow lane can resume only after its exact prior operand
        # has been admitted, and cannot recompute a stage that already ran.
        ready = np.flatnonzero((codes == 1) & (narrow_stages >= 0) & (narrow_stages < j))
        fresh = step(j, ready, cap, remember=False) if len(ready) else None
        events = []
        if j in prior:
            z, ids, nums, dens, signs, selectors = prior[j]
            events.append((z, ids, pad(nums, cap), pad(dens, cap), signs, selectors))
        if fresh is not None:
            events.append(fresh)
        if j in receipts:
            ids, top, den, sg, route = receipts[j]
            top = pad(top, max(cap, top.shape[-1]))
            den = pad(den, max(cap, den.shape[-1]))
            fit = ~(presence(top[:, :-cap], tables) | presence(den[:, :-cap], tables)).astype(bool)
            stored = ids[fit]
            a[stored, inputs+j] = top[fit, -cap:]
            b[stored, inputs+j] = den[fit, -cap:]
            sign[stored, inputs+j] = sg[fit]
            codes[stored], stages[stored] = 1, -1
            events.append((j, stored, a[stored, inputs+j].copy(), b[stored, inputs+j].copy(),
                           sg[fit], route[fit]))
        if events:
            merged = [np.concatenate(parts, axis=0) for parts in zip(*(x[1:] for x in events))]
            order = np.argsort(merged[0])
            trace.append((j, *(x[order] for x in merged)))
    if np.any((codes != 1) & (codes != -3)):
        return fallback(cap, "nonwidth_resume")
    return current(cap, trace, retained)
