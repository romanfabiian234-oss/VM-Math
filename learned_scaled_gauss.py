"""Opt-in Gauss–Jordan execution over bounded learned rational bit registers."""
import numpy as np

from adaptive_system_width import pad
from discrete_fraction_runtime import compare_lanes, presence
from four_op_register_runtime import execute
from learned_gauss_three import ERR, certify


def _work_row(sign, num, den, plan, backend, routes):
    # Every augmented cell is a separate lane with the same row operation.
    code = np.tile(np.asarray(plan, dtype=np.int16)[None], (len(sign), 1, 1))
    s, n, d, statuses, stages, trace = execute(
        sign, num, den, code, backend, routes, trace=True
    )
    calls = sum(len(lanes) for _, lanes, *_ in trace) + int((statuses != 1).sum())
    return (s, n, d), statuses, stages, trace, calls


def _readonly_array(value):
    # Use an immutable bytes owner, so callers cannot re-enable array writes.
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def gauss(s, n, d, b, ar, select, *, promote_to=None, state_select=None, pivot_prefix=(),
          precision_select=None, operation_observer=None, max_size=6):
    """Solve one typed N×N system without a scalar oracle.

    The default dimension bound is 6; callers may opt in to 7 or 8.
    The caller's select(eligible, unit) gets independent boolean vectors, with
    unit indicating an eligible pivot of either sign. It returns an eligible
    row index, or -1 iff no row is eligible. Traces are owned snapshots. A
    failure exposes partial pivot metadata, never a final rank or solution.
    Optional precision promotion retries only the overflowing operation;
    all earlier exact register states remain certified and unchanged.
    Optional state_select(eligible, unit, col, s, n, d) replaces select at
    non-replayed columns and receives immutable copies of the current registers
    and masks, after any earlier promotions and before the pivot operation.
    pivot_prefix is a contiguous sequence of row decisions starting at column
    zero (including -1 for skipped columns). Decisions are replayed from the
    original inputs through the same arithmetic and guards, without calling
    either pivot selector on those columns.
    precision_select(phase, col, row, width, cap, s, n, d) may request early
    zero-padding, strictly by returning a boolean. It sees the packed operand
    lanes of a new operation only when width < cap. The observer
    (phase, col, row, width, s, n, d, codes) sees the packed inputs and lane
    statuses of every attempt, including reactive retries. Both see immutable
    copies; early promotions are recorded separately from reactive promotions.
    """
    if type(max_size) is not int or not 2 <= max_size <= 8:
        raise ValueError("invalid matrix size bound")
    if (not all(isinstance(z, np.ndarray) for z in (s, n, d))
            or n.ndim != 3 or not 2 <= n.shape[0] <= max_size
            or n.shape[1] != n.shape[0]+1 or not 1 <= n.shape[2] <= 30
            or n.shape != d.shape or s.shape != n.shape[:2]
            or any(z.dtype.kind not in "biu" or np.any((z != 0) & (z != 1))
                   for z in (s, n, d))
            or not callable(select)):
        raise ValueError("expected N×(N+1) signed bit registers and a pivot selector")
    size, cells, width = n.shape
    if state_select is not None and not callable(state_select):
        raise ValueError("invalid stateful pivot selector")
    if any(fn is not None and not callable(fn) for fn in (precision_select, operation_observer)):
        raise ValueError("invalid precision hook")
    if not isinstance(pivot_prefix, (tuple, list)) or len(pivot_prefix) > size:
        raise ValueError("invalid contiguous pivot prefix")
    pivot_prefix = tuple(pivot_prefix)
    cap=width if promote_to is None else promote_to
    if type(cap) is not int or not width<=cap<=30:raise ValueError("invalid promotion width")
    t = b[0]
    t.validate()
    if (not isinstance(ar, np.ndarray) or ar.shape != (4, 2, 2)
            or ar.dtype.kind not in "iu" or np.any((ar < 0) | (ar > 3))):
        raise ValueError("bad learned route")
    s, n, d = (v.astype(np.uint8, copy=True) for v in (s, n, d))
    out = dict(status="pending", width=width, pivots=[], records=[], arithmetic=[],
               failure=None, calls=0, final=None, rank=None, augmented_rank=None,
               pivot_columns=[], free_columns=None, free_variables=None,
               witness=None, contradiction=None, promotions=[], early_promotions=[])

    def fail(status, *where):
        out.update(status=status, failure=where)
        return out

    def widen(log, col, stage, row):
        nonlocal n,d,width
        out[log].append((col,stage,row,width,cap))
        n,d=pad(n,cap),pad(d,cap)
        width=cap;out["width"]=width

    def promote(codes,col,stage,row):
        if not (width<cap and np.any(codes==-3) and np.all((codes==1)|(codes==-3))):
            return False
        widen("promotions",col,stage,row)
        return True

    def early(stage, col, row, s_lane, n_lane, d_lane):
        if precision_select is None or width >= cap:
            return False
        choice = precision_select(stage, col, row, width, cap, *(
            _readonly_array(x) for x in (s_lane, n_lane, d_lane)
        ))
        if not isinstance(choice, (bool, np.bool_)):
            raise ValueError("precision selector must return a boolean")
        if choice:
            widen("early_promotions", col, stage, row)
        return choice

    def observe(stage, col, row, s_lane, n_lane, d_lane, codes):
        if operation_observer is not None:
            operation_observer(stage, col, row, width, *(
                _readonly_array(x) for x in (s_lane, n_lane, d_lane, codes)
            ))

    invalid = np.argwhere(~presence(d.reshape(-1, width), t).reshape(size, cells).astype(bool))
    if len(invalid):
        row, cell = map(int, invalid[0])
        return fail("zero_denominator", None, "input", row, cell)
    # Canonicalize signed zero; this is a bit gate, not a scalar conversion.
    s *= presence(n.reshape(-1, width), t).reshape(size, cells)
    for col in range(size):
        rank = len(out["pivot_columns"])
        nz = presence(n[:, col], t).astype(bool)
        mask = nz & (np.arange(size) >= rank)
        unit = mask & (compare_lanes(n[:, col], d[:, col], t) == 1)
        if col < len(pivot_prefix):
            row = pivot_prefix[col]
        elif state_select is not None:
            row = state_select(_readonly_array(mask), _readonly_array(unit), col,
                               _readonly_array(s), _readonly_array(n), _readonly_array(d))
        else:
            row = select(mask.copy(), unit.copy())
        if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)):
            return fail("invalid_pivot", col, "select", None)
        row = int(row)
        out["pivots"].append((col, row))
        if row == -1:
            if mask.any():
                return fail("pivot_refusal", col, "select", row)
            continue
        if not 0 <= row < size or not mask[row]:
            return fail("invalid_pivot", col, "select", row)

        if row != rank:
            for z in (s, n, d):
                z[[rank, row]] = z[[row, rank]]
            out["records"].append((col, "swap", row, certify(s, n, d)))
        if not (unit[row] and s[rank, col] == 0):
            while True:
                sr = np.stack((s[rank], np.repeat(s[rank, col], cells)), axis=1)
                nr = np.stack((n[rank], np.repeat(n[rank, col:col+1], cells, axis=0)), axis=1)
                dr = np.stack((d[rank], np.repeat(d[rank, col:col+1], cells, axis=0)), axis=1)
                if early("normalize", col, rank, sr, nr, dr):
                    continue
                res, codes, stages, trace, calls = _work_row(sr, nr, dr, ((3, 0, 1),), b, ar)
                out["calls"] += calls
                out["arithmetic"].append((col, "normalize", rank, codes.copy(), stages.copy(), trace))
                observe("normalize", col, rank, sr, nr, dr, codes)
                if not promote(codes,col,"normalize",rank):break
            if not (codes == 1).all():
                cell = int(np.flatnonzero(codes != 1)[0])
                return fail(ERR[int(codes[cell])], col, "normalize", rank, cell, int(stages[cell]))
            s[rank], n[rank], d[rank] = res
            out["records"].append((col, "normalize", rank, certify(s, n, d)))

        for target in range(size):
            if target == rank or not presence(n[target:target+1, col], t)[0]:
                continue
            while True:
                sr = np.stack((s[target], np.repeat(s[target, col], cells), s[rank]), axis=1)
                nr = np.stack((n[target], np.repeat(n[target, col:col+1], cells, axis=0), n[rank]), axis=1)
                dr = np.stack((d[target], np.repeat(d[target, col:col+1], cells, axis=0), d[rank]), axis=1)
                if early("eliminate", col, target, sr, nr, dr):
                    continue
                res, codes, stages, trace, calls = _work_row(sr, nr, dr, ((2, 1, 2), (1, 0, 3)), b, ar)
                out["calls"] += calls
                out["arithmetic"].append((col, "eliminate", target, codes.copy(), stages.copy(), trace))
                observe("eliminate", col, target, sr, nr, dr, codes)
                if not promote(codes,col,"eliminate",target):break
            if not (codes == 1).all():
                cell = int(np.flatnonzero(codes != 1)[0])
                return fail(ERR[int(codes[cell])], col, "eliminate", target, cell, int(stages[cell]))
            s[target], n[target], d[target] = res
            out["records"].append((col, "eliminate", target, certify(s, n, d)))
        out["pivot_columns"].append(col)

    nz = presence(n.reshape(-1, width), t).reshape(size, cells).astype(bool)
    keep = out["pivot_columns"]
    rank = len(keep)
    for row, col in enumerate(keep):
        if (not nz[row, col] or nz[:, col].sum() != 1 or nz[row, :col].any()
                or s[row, col] or compare_lanes(n[row:row+1, col], d[row:row+1, col], t)[0] != 1):
            return fail("invalid_final", col, "verify_pivot", row)
    if nz[rank:, :size].any():
        return fail("invalid_final", None, "verify_zero_rows")
    witnesses = np.flatnonzero(~nz[:, :size].any(1) & nz[:, size])
    witness = int(witnesses[0]) if len(witnesses) else None
    free = tuple(i for i in range(size) if i not in keep)
    status = "none" if witness is not None else "unique" if rank == size else "infinite"
    out.update(status=status, final=certify(s, n, d), rank=rank,
               augmented_rank=rank + int(witness is not None),
               free_columns=free, free_variables=free, witness=witness,
               contradiction=certify(s[witness], n[witness], d[witness]) if witness is not None else None)
    return out
