"""Packed-preoperand precision features; no execution, reduction or lookahead."""

import numpy as np
from torch import nn


MAX_WIDTH = 30
FEATURES = (
    "eliminate", "column", "row", "current_width", "promotion_cap", "lane_count",
    "nonzero_lhs", "nonzero_rhs", "nonzero_third", "negative_lhs", "negative_rhs",
    "negative_third", "lhs_num_max", "lhs_den_max", "rhs_num_max", "rhs_den_max",
    "third_num_max", "third_den_max", "lhs_num_mean", "lhs_den_mean",
    "third_num_mean", "third_den_mean", "first_num_bound", "first_den_bound",
    "last_num_bound", "last_den_bound", "peak_bound", "overflow_bound_lane_share",
    "bound_minus_width",
)
FEATURE_DIM = len(FEATURES)


def _height(bits):
    return np.max(bits * np.arange(bits.shape[-1], 0, -1, dtype=np.int16), axis=-1)


def _product(ha, hb):
    """Upper bit height of a product from operand heights alone."""
    return np.where((ha == 0) | (hb == 0), 0, ha + hb - ((ha == 1) | (hb == 1)))


def _inputs(phase, col, row, width, cap, s, n, d):
    s, n, d = map(np.asarray, (s, n, d))
    if (phase not in ("normalize", "eliminate") or
            any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                for v in (col, row, width, cap)) or not 1 <= width <= cap <= MAX_WIDTH
            or n.ndim != 3 or n.shape[1:] != (2 if phase == "normalize" else 3, width)
            or not 3 <= n.shape[0] <= 7 or not 0 <= col < n.shape[0]-1
            or not 0 <= row < n.shape[0]-1 or s.shape != n.shape[:2] or d.shape != n.shape
            or any(z.dtype.kind not in "biu" or np.any((z != 0) & (z != 1))
                   for z in (s, n, d))):
        raise ValueError("invalid pre-operation packed lanes")
    hn, hd = _height(n), _height(d)
    if np.any(hd == 0) or (phase == "normalize" and np.any(hn[:, 1] == 0)):
        raise ValueError("invalid denominator or zero pivot divisor")
    return s.astype(bool) & (hn > 0), hn, hd


def _bounds(phase, sign, hn, hd):
    if phase == "normalize":
        # (a/b)/(c/d) = (a*d)/(b*c). Zero is canonically 0/1.
        top = _product(hn[:, 0], hd[:, 1])
        den = np.where(top == 0, 1, _product(hd[:, 0], hn[:, 1]))
        return top, den, top, den

    # First a fresh product register for (c/d)*(e/f); then subtract it from
    # a/b. Cross products give safe upper bounds even without assuming GCD
    # reduction. The first register matters even if the final result is small.
    top = _product(hn[:, 1], hn[:, 2])
    den = np.where(top == 0, 1, _product(hd[:, 1], hd[:, 2]))
    a = _product(hn[:, 0], den)
    b = _product(top, hd[:, 0])
    diff = sign[:, 1] ^ sign[:, 2] ^ sign[:, 0]
    last_top = np.maximum(a, b) + (diff & (a > 0) & (b > 0))
    last_den = _product(hd[:, 0], den)
    # Skip a cross product where the other rational is zero; the reduced
    # mathematical result equals the live operand (up to sign).
    last_top = np.where(top == 0, hn[:, 0], np.where(hn[:, 0] == 0, top, last_top))
    last_den = np.where(top == 0, hd[:, 0], np.where(hn[:, 0] == 0, den, last_den))
    return top, den, last_top, last_den


def conservative_bound(phase, col, row, width, cap, s, n, d):
    """Upper bit-height of output registers for ideal rational semantics.

    Includes the stored multiplication before elimination subtracts. A
    bound above the width is only an alarm: cancellation/reduction may
    permit the actual write. Not a guarantee about the learned backend.
    """
    sign, hn, hd = _inputs(phase, col, row, width, cap, s, n, d)
    return int(np.maximum.reduce(_bounds(phase, sign, hn, hd)).max())


def conservative_alarm(phase, col, row, width, cap, s, n, d):
    return width < cap and conservative_bound(phase, col, row, width, cap, s, n, d) > width


def width_features(phase, col, row, width, cap, s, n, d):
    """One fixed-schema float32 vector from read-only pre-operation lanes."""
    sign, hn, hd = _inputs(phase, col, row, width, cap, s, n, d)
    stages = _bounds(phase, sign, hn, hd)
    peak = np.maximum.reduce(stages)
    third = phase == "eliminate"
    m, w = MAX_WIDTH, 2 * MAX_WIDTH
    return np.asarray((
        third, col / 5, row / 5, width / m, cap / m, len(hn) / 7,
        np.mean(hn[:, 0] > 0), np.mean(hn[:, 1] > 0), np.mean(hn[:, 2] > 0) if third else 0,
        np.mean(sign[:, 0]), np.mean(sign[:, 1]), np.mean(sign[:, 2]) if third else 0,
        hn[:, 0].max() / m, hd[:, 0].max() / m, hn[:, 1].max() / m, hd[:, 1].max() / m,
        hn[:, 2].max() / m if third else 0, hd[:, 2].max() / m if third else 0,
        hn[:, 0].mean() / m, hd[:, 0].mean() / m,
        hn[:, 2].mean() / m if third else 0, hd[:, 2].mean() / m if third else 0,
        *(x.max() / w for x in stages),
        peak.max() / w, np.mean(peak > width), (int(peak.max()) - width) / w,
    ), dtype=np.float32)


class BinaryWidthRisk(nn.Module):
    """Shared small binary-logit MLP; a high logit predicts reactive retry."""

    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        if type(feature_dim) is not int or not 1 <= feature_dim <= 64:
            raise ValueError("invalid width-scheduler feature dimension")
        self.net = nn.Sequential(nn.Linear(feature_dim, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1)
