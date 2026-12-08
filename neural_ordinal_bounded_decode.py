"""Opt-in bounded decoder for a single learned Gaussian ordinal head.

The shortcut certifies a threshold decision within a deliberately padded CPU
float32 numerical envelope; it does not reproduce the softmax probability.
Unsupported dtypes/devices and inconclusive intervals use the reference grid.
"""
from __future__ import annotations

import math

import torch

_F32_U = 2.0 ** -24
# A deliberately loose CPU softmax reduction/exp envelope; no device/library
# agnostic bitwise floating-point claim is made for the shortcut.
_PROB_PAD = 2.0 ** -16
_LOCAL_RADIUS = 2


def _inputs(center, scale, cap, threshold):
    if type(cap) is not int or not 1 <= cap <= 31:
        raise ValueError("cap must be integer in [1,31]")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if not isinstance(center, torch.Tensor):
        center = torch.tensor(center, dtype=torch.float32)
    if not isinstance(scale, torch.Tensor):
        scale = torch.tensor(scale, dtype=center.dtype, device=center.device)
    if (center.ndim != 0 or scale.ndim != 0 or not center.is_floating_point()
            or center.device != scale.device or center.dtype != scale.dtype):
        raise ValueError("center and scale must share a scalar floating dtype/device")
    return center, scale


def _out(status, reason, *, choice=None, accepted=False, scored=0,
         fell_back=False, interval=None, probability=None, local=0, grid=0, tail_terms=0):
    return {"status": status, "reason": reason, "choice": choice,
            "accepted": accepted, "scored": scored, "fell_back": fell_back,
            "confidence_interval": interval, "probability": probability,
            "local_exponentials": local, "grid_scores": grid,
            "tail_expm1_evaluations": tail_terms}


def _guard(z, s, cap):
    if not math.isfinite(z) or not math.isfinite(s) or s <= 0:
        return _out("uncertain", "nonfinite_or_nonpositive_ordinal_geometry")
    if z <= -cap - .5 or z >= cap + .5:
        return _out("overflow", "latent_outside_decoder_range")
    return None


def _grid(center, scale, cap, threshold, *, fell_back=False, local=0, tail_terms=0):
    x = torch.arange(-cap, cap + 1, device=center.device, dtype=center.dtype)
    scores = -(center - x).square() * scale
    prob, ix = scores.softmax(0).max(0)
    p, choice = float(prob), int(ix) - cap
    n = len(x)
    if not math.isfinite(p):
        return _out("uncertain", "nonfinite_grid", scored=n+local, fell_back=fell_back,
                    grid=n, local=local, tail_terms=tail_terms)
    ok = p >= threshold
    return _out("ok" if ok else "uncertain", "grid" if ok else "low_value_confidence",
                choice=choice, accepted=ok, scored=n+local, fell_back=fell_back,
                interval=[p, p], probability=p, grid=n, local=local, tail_terms=tail_terms)


@torch.inference_mode()
def decode_grid(center, scale, *, cap=31, threshold=.50):
    """Original ordinal logits, lower-index tie, full torch softmax."""
    center, scale = _inputs(center, scale, cap, threshold)
    reason = _guard(float(center), float(scale), cap)
    return reason if reason is not None else _grid(center, scale, cap, threshold)


def _side_tail(n, first_distance, d0, s):
    """Outward tail: exact real ratios shrink as distance increases."""
    if not n:
        return 0.
    first = math.exp(-s * (first_distance*first_distance-d0*d0))
    # After the first omitted class, its next ratio is already an upper
    # bound on all following ratios. Finite cap also bounds by n*first.
    denom = -math.expm1(-s*(2*first_distance+1))
    return min(n*first, first/denom) if denom > 0 else n*first


@torch.inference_mode()
def decode_bounded(center, scale, *, cap=31, threshold=.50):
    """Bound the non-winning mass using nearby terms and outward tails."""
    center, scale = _inputs(center, scale, cap, threshold)
    z,s = float(center), float(scale)
    reason = _guard(z,s,cap)
    if reason is not None:
        return reason
    if (center.device.type != "cpu" or center.dtype != torch.float32
            or not 2.0**-20 <= s <= 2.0**14):
        return _grid(center,scale,cap,threshold,fell_back=True)
    # Check the nearest distinct competitor with the analytically nearest
    # candidates. Near half-integer ties (including rounded Torch ties),
    # let torch.max establish the same lower-index tie resolution.
    down = max(-cap,min(cap,math.floor(z)))
    up = max(-cap,min(cap,math.ceil(z)))
    choice = min((down,up), key=lambda j:(abs(z-j),j))
    d0 = abs(z-choice)
    neighbors = [j for j in (choice-1,choice+1) if -cap<=j<=cap]
    second_distance = min(abs(z-j) for j in neighbors)
    # SUB, square and MUL errors in float32 logits. Use worst magnitude
    # across the grid, then twice that bound for shifted differences.
    max_dist = max(abs(z-cap),abs(z+cap))
    logit_delta = 12 * _F32_U * s * max_dist * max_dist
    if s*(second_distance*second_distance-d0*d0) <= logit_delta:
        return _grid(center,scale,cap,threshold,fell_back=True)

    lo, hi = max(-cap,choice-_LOCAL_RADIUS), min(cap,choice+_LOCAL_RADIUS)
    terms = [math.exp(-s*((z-j)*(z-j)-d0*d0)) for j in range(lo,hi+1) if j!=choice]
    local = len(terms)
    total = math.fsum(terms)
    tail = 0.
    tail_terms = 0
    if lo > -cap:
        tail+=_side_tail(lo+cap,abs(z-(lo-1)),d0,s);local+=1;tail_terms+=1
    if hi < cap:
        tail+=_side_tail(cap-hi,abs(z-(hi+1)),d0,s);local+=1;tail_terms+=1
    # Exponentials of rounded logit differences lie inside scaled bounds.
    # Clamp huge eta to a safe broad bound rather than overflowing host exp.
    if logit_delta>25:
        return _grid(center,scale,cap,threshold,fell_back=True,local=local,tail_terms=tail_terms)
    factor=math.exp(logit_delta)
    lower=max(0.,1/(1+(total+tail+1e-14)*factor)-_PROB_PAD)
    upper=min(1.,1/(1+max(0.,total-1e-14)/factor)+_PROB_PAD)
    if lower >= threshold or upper < threshold:
        ok=lower>=threshold
        return _out("ok" if ok else "uncertain",
                    "bounded_interval" if ok else "low_value_confidence",
                    choice=choice,accepted=ok,scored=local,interval=[lower,upper],local=local,tail_terms=tail_terms)
    return _grid(center,scale,cap,threshold,fell_back=True,local=local,tail_terms=tail_terms)
