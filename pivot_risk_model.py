"""Small neural pivot ranker over the current packed registers (no arithmetic rollout)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HEIGHT_CAP = 30
FEATURES = (
    "pivot_num_height", "pivot_den_height", "pivot_height_sum",
    "pivot_height_delta", "pivot_unit", "pivot_negative",
    "row_nonzero_coefficients", "row_max_num_height", "row_max_den_height",
    "row_mean_num_height", "row_mean_den_height", "row_max_cell_height_sum",
    "rhs_num_height", "rhs_den_height", "nonzero_others_in_column",
    "other_max_num_height_in_column", "other_max_den_height_in_column",
    "eligible_count", "system_size", "column_index", "register_width",
)
FEATURE_DIM = len(FEATURES)


def _inputs(eligible, unit, col, s, n, d):
    eligible, unit = np.asarray(eligible), np.asarray(unit)
    s, n, d = map(np.asarray, (s, n, d))
    if n.ndim != 3:
        raise ValueError("expected packed big-endian bit registers")
    size, cells, width = n.shape
    if (not 2 <= size <= 6 or cells != size + 1 or not 1 <= width <= HEIGHT_CAP
            or d.shape != n.shape or s.shape != (size, cells)
            or eligible.shape != (size,) or unit.shape != (size,)
            or isinstance(col, (bool, np.bool_))
            or not isinstance(col, (int, np.integer)) or not 0 <= col < size
            or any(z.dtype.kind not in "biu" or np.any((z != 0) & (z != 1))
                   for z in (eligible, unit, s, n, d))
            or np.any(unit & ~eligible.astype(bool))):
        raise ValueError("invalid pivot state")
    return np.flatnonzero(eligible).astype(np.int64, copy=False), unit, s, n, d


def _height(bits):
    # MSB first, as adaptive_system_width.pad prepends zeros; H(0)=0.
    return np.max(bits * np.arange(bits.shape[-1], 0, -1, dtype=np.int16), axis=-1)


def candidate_features(eligible, unit, col, s, n, d):
    """Return physical candidate rows and float32 features in FEATURES order.

    Packed registers and candidate masks are read-only inputs. Uses bit
    heights and structural counts only; no conversion to rational values,
    predicted updates, active probes or access to a reference solution.
    Heights use a fixed cap so padding cannot alter them. Width itself is
    available explicitly to represent overflow headroom.
    """
    rows, unit, s, n, d = _inputs(eligible, unit, col, s, n, d)
    size, cells, width = n.shape
    out = np.empty((len(rows), FEATURE_DIM), dtype=np.float32)
    if not len(rows):
        return rows, out
    hn, hd = _height(n), _height(d)
    cap = HEIGHT_CAP
    for i, r in enumerate(rows):
        an, ad = hn[r], hd[r]
        pn, pd = int(an[col]), int(ad[col])
        other = (np.arange(size) != r) & (hn[:, col] > 0)
        out[i] = (
            pn / cap, pd / cap, (pn + pd) / (2 * cap), (pn - pd) / cap,
            unit[r], s[r, col], np.count_nonzero(an[:-1]) / size,
            an.max() / cap, ad.max() / cap, an.mean() / cap, ad.mean() / cap,
            (an + ad).max() / (2 * cap), an[-1] / cap, ad[-1] / cap,
            np.count_nonzero(other) / (size - 1),
            hn[other, col].max(initial=0) / cap, hd[other, col].max(initial=0) / cap,
            len(rows) / 6, size / 6, col / 5, width / cap,
        )
    return rows, out


class PivotRisk(nn.Module):
    """A shared candidate scorer; higher score means preferable (less risk)."""

    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        if type(feature_dim) is not int or not 1 <= feature_dim <= 64:
            raise ValueError("invalid pivot feature dimension")
        self.net = nn.Sequential(nn.Linear(feature_dim, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1)


def pairwise_loss(scores, costs):
    """Logistic ranking for a single context; ignore equal offline costs."""
    if scores.ndim != 1 or costs.shape != scores.shape:
        raise ValueError("expected one set of aligned candidate scores and costs")
    if not torch.isfinite(costs).all() or not torch.isfinite(scores).all():
        raise ValueError("nonfinite pivot score or offline cost")
    best, worse = (costs[:, None] < costs[None, :]).nonzero(as_tuple=True)
    if not best.numel():
        return scores.sum() * 0
    return F.softplus(scores[worse] - scores[best]).mean()


def select_ranked(rows, scores):
    """Select greatest learned score; exact ties prefer lower physical row."""
    rows, scores = np.asarray(rows), np.asarray(scores)
    if (rows.ndim != 1 or rows.shape != scores.shape or rows.dtype.kind not in "iu"
            or np.any(rows < 0) or len(np.unique(rows)) != rows.size
            or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all()):
        raise ValueError("invalid pivot ranks")
    if not rows.size:
        return -1
    return int(rows[scores == scores.max()].min())


def select_height(eligible, unit, col, s, n, d):
    """Minimize pivot numerator+denominator bit-height, then prefer a unit.

    Any remaining tie chooses the lower row. A unit with a higher bit-height
    does not override the scalar height here; this is not the unit-first policy.
    """
    rows, unit, _, n, d = _inputs(eligible, unit, col, s, n, d)
    if not rows.size:
        return -1
    h = _height(n[rows, col]) + _height(d[rows, col])
    best = rows[h == h.min()]
    units = best[unit[best].astype(bool)]
    return int(units.min() if units.size else best.min())
