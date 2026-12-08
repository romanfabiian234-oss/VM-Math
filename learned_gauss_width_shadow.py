"""Opt-in learned Gauss–Jordan with operation-local precision promotion."""
import numpy as np

from adaptive_system_width import pad
from discrete_fraction_runtime import compare_lanes, presence
from learned_gauss_three import ERR, certify
from learned_scaled_gauss import _readonly_array, _work_row


def gauss_shadow(s, n, d, b, ar, select, *, cap=30, precision_select=None, max_size=6,
                 _reuse_receipts=False, _receipt_local=False, _scratch_cap=None):
    """Keep the stored width narrow when only an operation's temporaries need cap.

    The selector and runtime guards have the same semantics as scaled gauss.
    A strict boolean precision_select receives immutable packed input lanes,
    and may bypass the narrow attempt. No wide failure commits a row. A
    successful wide result commits atomically, widening storage only if any
    final numerator or denominator needs the extra bits.

    arithmetic_widths lines up with arithmetic attempts. Shadow events record
    col, phase, row, old_width, attempt_width, reason, store_width, and status.
    The reason is early or retry, and status is ok or an arithmetic error.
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
    if type(cap) is not int or not width <= cap <= 30:
        raise ValueError("invalid shadow cap")
    if precision_select is not None and not callable(precision_select):
        raise ValueError("invalid precision selector")
    t = b[0]
    t.validate()
    if (not isinstance(ar, np.ndarray) or ar.shape != (4, 2, 2)
            or ar.dtype.kind not in "iu" or np.any((ar < 0) | (ar > 3))):
        raise ValueError("bad learned route")
    s, n, d = (v.astype(np.uint8, copy=True) for v in (s, n, d))
    out = dict(status="pending", width=width, pivots=[], records=[], arithmetic=[],
               failure=None, calls=0, final=None, rank=None, augmented_rank=None,
               pivot_columns=[], free_columns=None, free_variables=None,
               witness=None, contradiction=None, promotions=[], early_promotions=[],
               shadow_events=[], arithmetic_widths=[])
    if _reuse_receipts:
        if precision_select is not None:
            raise ValueError("receipt reuse isolates the original reactive precision policy")
        out["receipt_events"]=[]
    if _scratch_cap is not None:
        if (not _reuse_receipts or not _receipt_local or type(_scratch_cap) is not int
                or not cap <= _scratch_cap <= 60):
            raise ValueError("invalid operation-local scratch cap")
        out["scratch_events"]=[]
        out["scratch_costs"]=dict(multiply=0,scratch_subtract=0,wide_bit_products=0)

    def fail(status, *where):
        out.update(status=status, failure=where)
        return out

    def operate(phase, col, row, lanes, plan):
        nonlocal n, d, width
        narrow = width
        if _reuse_receipts and (narrow < cap or (_scratch_cap is not None and phase=="eliminate")):
            from width_receipt_kernel import execute_receipt
            z=execute_receipt(*lanes,plan,b,ar,cap=cap,scratch_cap=_scratch_cap)
            out["calls"]+=z["attempted_lanes"]
            effective=z["width"];value=z["value"]
            scratch=z.get("scratch")
            if scratch is not None:
                out["scratch_events"].append(dict(col=col,phase=phase,row=row,**scratch))
                for key,count in scratch["costs"].items():
                    out["scratch_costs"][key]+=count
                out["calls"]+=scratch["costs"]["multiply"]+scratch["costs"]["scratch_subtract"]
            if effective!=narrow:
                # Retain the actual narrow transcript and the logical cap
                # transcript (which includes exact reused canonical writes).
                # Only actual lane attempts contribute to out["calls"].
                out["arithmetic"].append((col,phase,row,z["narrow_codes"],z["narrow_stages"],z["narrow_trace"]))
                out["arithmetic_widths"].append(narrow)
                bad=np.flatnonzero(z["codes"]!=1)
                nn,dd=value[1:]
                retain=_receipt_local and not len(bad) and not (
                    presence(nn[:,:-narrow],t).any() or presence(dd[:,:-narrow],t).any())
                if retain:
                    value=(value[0],nn[:,-narrow:],dd[:,-narrow:])
                if not (_receipt_local and (retain or len(bad))):
                    n,d=pad(n,cap),pad(d,cap);width=cap;out["width"]=cap
                    out["promotions"].append((col,phase,row,narrow,cap))
                if _receipt_local:
                    out["shadow_events"].append(dict(col=col,phase=phase,row=row,old_width=narrow,
                        attempt_width=cap,reason="retry",store_width=width,
                        status=ERR[int(z["codes"][bad[0]])] if len(bad) else "ok"))
            out["arithmetic"].append((col,phase,row,z.get("ordinary_codes",z["codes"]),
                                      z.get("ordinary_stages",z["stages"]),z["trace"]))
            out["arithmetic_widths"].append(effective)
            if effective!=narrow or z["fallback"]:
                out["receipt_events"].append(dict(col=col,phase=phase,row=row,prior_width=narrow,
                    effective_width=effective,reused=z["reused"],actual_attempts=z["attempted_lanes"],fallback=z["fallback"]))
            return value,z["codes"],z["stages"]
        volunteered = False
        if precision_select is not None and narrow < cap:
            volunteered = precision_select(phase, col, row, narrow, cap, *(
                _readonly_array(x) for x in lanes
            ))
            if not isinstance(volunteered, (bool, np.bool_)):
                raise ValueError("precision selector must return a boolean")

        def attempt(at, pack):
            result, codes, stages, trace, calls = _work_row(*pack, plan, b, ar)
            out["calls"] += calls
            out["arithmetic"].append((col, phase, row, codes.copy(), stages.copy(), trace))
            out["arithmetic_widths"].append(at)
            return result, codes, stages

        if not volunteered:
            result, codes, stages = attempt(narrow, lanes)
            if not (narrow < cap and np.any(codes == -3)
                    and np.all((codes == 1) | (codes == -3))):
                return result, codes, stages

        sign, num, den = lanes
        result, codes, stages = attempt(cap, (sign, pad(num, cap), pad(den, cap)))
        origin = "early" if volunteered else "retry"
        failed = np.flatnonzero(codes != 1)
        status = ERR[int(codes[failed[0]])] if len(failed) else "ok"
        if not len(failed):
            dst_s, dst_n, dst_d = result
            if (presence(dst_n[:, :-narrow], t).any()
                    or presence(dst_d[:, :-narrow], t).any()):
                # The completed wide result is already valid; do not rerun it.
                n, d = pad(n, cap), pad(d, cap)
                width = cap
                out["width"] = cap
                ledger = "early_promotions" if volunteered else "promotions"
                out[ledger].append((col, phase, row, narrow, cap))
            else:
                result = dst_s, dst_n[:, -narrow:], dst_d[:, -narrow:]
        out["shadow_events"].append(dict(col=col, phase=phase, row=row, old_width=narrow,
                                         attempt_width=cap, reason=origin, store_width=width,
                                         status=status))
        return result, codes, stages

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
            sr = np.stack((s[rank], np.repeat(s[rank, col], cells)), axis=1)
            nr = np.stack((n[rank], np.repeat(n[rank, col:col+1], cells, axis=0)), axis=1)
            dr = np.stack((d[rank], np.repeat(d[rank, col:col+1], cells, axis=0)), axis=1)
            res, codes, stages = operate("normalize", col, rank, (sr, nr, dr), ((3, 0, 1),))
            if not (codes == 1).all():
                cell = int(np.flatnonzero(codes != 1)[0])
                return fail(ERR[int(codes[cell])], col, "normalize", rank, cell, int(stages[cell]))
            s[rank], n[rank], d[rank] = res
            out["records"].append((col, "normalize", rank, certify(s, n, d)))

        for target in range(size):
            if target == rank or not presence(n[target:target+1, col], t)[0]:
                continue
            sr = np.stack((s[target], np.repeat(s[target, col], cells), s[rank]), axis=1)
            nr = np.stack((n[target], np.repeat(n[target, col:col+1], cells, axis=0), n[rank]), axis=1)
            dr = np.stack((d[target], np.repeat(d[target, col:col+1], cells, axis=0), d[rank]), axis=1)
            res, codes, stages = operate("eliminate", col, target, (sr, nr, dr), ((2, 1, 2), (1, 0, 3)))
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



def gauss_receipt(s,n,d,b,ar,select,*,cap=30,max_size=6):
    """Opt-in global reactive policy with retained exact learned row writes."""
    return gauss_shadow(s,n,d,b,ar,select,cap=cap,max_size=max_size,_reuse_receipts=True)



def gauss_shadow_receipt(s,n,d,b,ar,select,*,cap=30,max_size=6,scratch_cap=None):
    """Opt-in operation-local carry: use canonical receipts, keep narrow where possible."""
    return gauss_shadow(s,n,d,b,ar,select,cap=cap,max_size=max_size,
                        _reuse_receipts=True,_receipt_local=True,_scratch_cap=scratch_cap)
