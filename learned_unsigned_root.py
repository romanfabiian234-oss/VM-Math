"""Restoring unsigned square root over learned bit transitions."""
import numpy as np

from discrete_fraction_runtime import compare_lanes, presence
from discrete_gcd_runtime import subtract_lanes


def isqrt_bits(bits, tables, choose=None, *, trace=False):
    """Return floor roots and remainders for a batch of MSB-first bit arrays.

    choose receives an immutable vector of learned comparator labels (0 less,
    1 equal, 2 greater) and returns one boolean/0-or-1 decision per live lane:
    True subtracts the trial and appends root bit 1. A mismatch rejects that
    lane without correction. Outputs for refused lanes are zeroed. A status
    of 1 means valid, -1 a selector mismatch, and -2 an arithmetic guard
    failure. failure_stage is zero-based, or -1 for success.
    """
    if (not isinstance(bits, np.ndarray) or bits.ndim != 2 or not 1 <= len(bits) <= 65536
            or not 1 <= bits.shape[1] <= 30 or bits.dtype.kind not in "biu"
            or np.any((bits != 0) & (bits != 1))):
        raise ValueError("expected a bounded matrix of unsigned bit radicands")
    if (choose is not None and not callable(choose)) or type(trace) is not bool:
        raise ValueError("invalid root selector or tracing option")
    tables.validate()
    lanes, width = bits.shape
    digits = (width+1)//2
    work = digits+2
    pairs = np.pad(bits.astype(np.uint8, copy=False), ((0,0), (width%2,0))).reshape(lanes,digits,2)
    root = np.zeros((lanes,digits), dtype=np.uint8)
    rem = np.zeros((lanes,work), dtype=np.uint8)
    status = np.ones(lanes,dtype=np.int8)
    failure = np.full(lanes,-1,dtype=np.int16)
    journal = []

    def reject(ids, stage, code):
        status[ids] = code
        failure[ids] = stage

    for j in range(digits):
        live = np.flatnonzero(status == 1)
        if not len(live):
            break
        high = presence(rem[live,:2], tables).astype(bool)
        dropped = live[high]
        reject(dropped,j,-2)
        live = live[~high]
        brought = np.column_stack((rem[live,2:],pairs[live,j]))
        # trial = 4 * previous_root + 1; the destination has two spare bits.
        trial = np.zeros_like(brought)
        trial[:,:-2] = root[live]
        trial[:,-1] = 1
        rel = compare_lanes(brought,trial,tables)
        expected = rel != 0
        if choose is not None and len(live):
            readonly = np.frombuffer(rel.tobytes(),dtype=rel.dtype)
            decision = np.asarray(choose(readonly))
            if (decision.shape != expected.shape or decision.dtype.kind not in "biu"
                    or np.any((decision != 0) & (decision != 1))):
                raise ValueError("selector must return one binary decision per live lane")
            decision = decision.astype(bool,copy=False)
        else:
            decision = expected.copy()
        match = decision == expected
        reject(live[~match],j,-1)

        subtract = match & decision
        diff, borrow = subtract_lanes(brought[subtract],trial[subtract],tables.sub)
        fail_borrow = live[subtract][borrow != 0]
        reject(fail_borrow,j,-2)
        folded = brought.copy()
        folded[subtract] = diff
        good = status[live] == 1
        accepted = live[good]
        root[accepted,:-1] = root[accepted,1:]
        root[accepted,-1] = decision[good]
        rem[accepted] = folded[good]
        if trace:
            journal.append(dict(stage=j,lanes=live.copy(),overflow_lanes=dropped.copy(),
                                brought=brought.copy(),trial=trial.copy(),relation=rel.copy(),
                                expected=expected.copy(),decision=decision.copy(),
                                subtract_lanes=live[subtract].copy(),borrow=borrow.copy(),
                                written_lanes=accepted.copy(),root=root[accepted].copy(),
                                remainder=rem[accepted].copy()))

    if work > width:
        outside = (status == 1) & presence(rem[:,:-width],tables).astype(bool)
        reject(np.flatnonzero(outside),digits-1,-2)
        remainder = rem[:,-width:].copy()
    else:
        remainder = np.pad(rem,((0,0),(width-work,0)))
    valid = status == 1
    perfect = valid & ~presence(remainder,tables).astype(bool)
    root[~valid] = 0
    remainder[~valid] = 0
    return dict(root=root,remainder=remainder,perfect=perfect,status=status,
                failure_stage=failure,journal=journal)
