"""Bounded, coefficient-only candidate column orders and a tiny learned ranker."""

import numpy as np
import torch
from torch import nn


MAX_COLS = 8
MAX_BITS = 30
FEATURES = (
    "active_degree", "introduced_edges", "remaining_columns", "coefficient_count",
    "negative_share", "unit_magnitude_share", "min_combined_height",
    "max_combined_height", "mean_combined_height", "max_num_height", "max_den_height",
    "neighbors_mean_combined_height", "neighbors_max_combined_height",
    "active_graph_density", "register_width", "system_size",
)
FEATURE_DIM = len(FEATURES)


def _packed(s, n, d):
    """Inspect only coefficient lanes. The augmented RHS is never examined."""
    s, n, d = map(np.asarray, (s, n, d))
    if n.ndim != 3:
        raise ValueError("expected packed coefficient matrix")
    size, entries, width = n.shape
    if (not 2 <= size <= MAX_COLS or entries not in (size, size + 1)
            or not 1 <= width <= MAX_BITS or s.shape != (size, entries) or d.shape != n.shape):
        raise ValueError("invalid column-order register geometry")
    s, n, d = s[:, :size], n[:, :size], d[:, :size]
    if any(z.dtype.kind not in "biu" or np.any((z != 0) & (z != 1)) for z in (s, n, d)):
        raise ValueError("expected binary coefficient registers")
    return s, n, d


def _features(s, n, d):
    sign, num, den = _packed(s, n, d)
    width = num.shape[-1]
    size = len(num)
    weights = np.arange(width, 0, -1, dtype=np.int16)
    nh = (num * weights).max(axis=2)
    dh = (den * weights).max(axis=2)
    if np.any(dh == 0):
        raise ValueError("zero coefficient denominator")
    present = nh != 0
    inc = present.astype(np.int16)
    graph = (inc.T @ inc) != 0
    np.fill_diagonal(graph, False)
    h = nh + dh
    count = inc.sum(0)
    # Empty columns have no nonzero candidate height and sort early in min_height.
    min_height = np.where(count, np.where(present, h, 2 * MAX_BITS + 1).min(0), 0)
    peak = np.where(present, h, 0).max(0)
    avg = np.where(present, h, 0).sum(0) / np.maximum(1, count)
    neg = (present & sign.astype(bool)).sum(0) / np.maximum(1, count)
    unit = (present & np.all(num == den, axis=2)).sum(0) / np.maximum(1, count)
    nmax = nh.max(0)
    dmax = np.where(present, dh, 0).max(0)
    return graph, count, min_height, peak, avg, neg, unit, nmax, dmax, width, size


def _local(graph, alive, col):
    nbr = np.flatnonzero(graph[col] & alive)
    k = len(nbr)
    edges = int(np.count_nonzero(graph[np.ix_(nbr, nbr)])) // 2
    return nbr, k * (k - 1) // 2 - edges


def _remove(graph, alive, col, nbr):
    # Graph fill is a structural approximation, not algebraic elimination.
    graph[np.ix_(nbr, nbr)] = True
    graph[nbr, nbr] = False
    graph[col, :] = False
    graph[:, col] = False
    alive[col] = False


def _permutation(info, mode):
    graph, _, low, high, _, _, _, _, _, _, size = info
    graph = graph.copy()
    alive = np.ones(size, dtype=bool)
    out = []
    for _ in range(size):
        options = []
        for c in np.flatnonzero(alive):
            nbr, fill = _local(graph, alive, c)
            if mode == "min_degree":
                key = (len(nbr), fill, c)
            elif mode == "min_height":
                key = (low[c], high[c], c)
            elif mode == "combined":
                # Use normalized structural and magnitude terms, not a fit on held data.
                cost = len(nbr) / (size - 1) + (low[c] + high[c]) / (4 * MAX_BITS)
                key = (cost, fill, c)
            else:
                raise ValueError("unknown candidate order")
            options.append((key, c, nbr))
        _, c, nbr = min(options, key=lambda x: x[0])
        _remove(graph, alive, c, nbr)
        out.append(int(c))
    return tuple(out)


def orders(s, n, d):
    """Return a stable dict of named candidate permutations, deduplicated by order.

    A permutation lists original coefficient column indices in execution order.
    Identical candidates keep the first name (as-given, degree, height, combined).
    Column ties in the deterministic candidates use the lower physical index.
    """
    info = _features(s, n, d)
    out = {"as_given": tuple(range(info[-1]))}
    for mode in ("min_degree", "min_height", "combined"):
        p = _permutation(info, mode)
        if p not in out.values():
            out[mode] = p
    return out


def order_features(s, n, d, permutation):
    """Return padded (steps × features, valid_steps) without positions or RHS values."""
    (g, count, low, high, avg, neg, unit, nmax, dmax, width, size) = _features(s, n, d)
    p = np.asarray(permutation)
    if p.shape != (size,) or p.dtype.kind not in "iu" or not np.array_equal(np.sort(p), np.arange(size)):
        raise ValueError("expected a complete coefficient permutation")
    g = g.copy()
    alive = np.ones(size, dtype=bool)
    x = np.zeros((MAX_COLS, FEATURE_DIM), dtype=np.float32)
    for j, c in enumerate(p):
        nbr, fill = _local(g, alive, c)
        left = size - j
        x[j] = (
            len(nbr) / (MAX_COLS - 1), fill / ((MAX_COLS - 1) * (MAX_COLS - 2) / 2),
            left / MAX_COLS, count[c] / MAX_COLS, neg[c], unit[c],
            low[c] / (2 * MAX_BITS), high[c] / (2 * MAX_BITS), avg[c] / (2 * MAX_BITS),
            nmax[c] / MAX_BITS, dmax[c] / MAX_BITS,
            (avg[nbr].mean() if nbr.size else 0.) / (2 * MAX_BITS),
            high[nbr].max(initial=0) / (2 * MAX_BITS),
            np.count_nonzero(g) / max(1, left * (left - 1)),
            width / MAX_BITS, size / MAX_COLS,
        )
        _remove(g, alive, c, nbr)
    return x, np.arange(MAX_COLS) < size


class ColumnOrderRanker(nn.Module):
    """Shared recurrent sequence scorer; a larger score prefers the candidate."""

    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        if type(feature_dim) is not int or not 1 <= feature_dim <= 64:
            raise ValueError("invalid column-order feature dimension")
        self.feature_dim = feature_dim
        self.gru = nn.GRU(feature_dim, 12, batch_first=True)
        self.head = nn.Linear(12, 1)

    def forward(self, features, mask):
        if (features.ndim < 2 or features.shape[-2:] != (MAX_COLS, self.feature_dim)
                or mask.shape != features.shape[:-1] or mask.dtype != torch.bool):
            raise ValueError("expected aligned padded feature sequences and boolean masks")
        z = features.reshape(-1, MAX_COLS, self.feature_dim)
        valid = mask.reshape(-1, MAX_COLS)
        end = valid.sum(dim=-1)
        if bool(((end < 2) | (valid != (torch.arange(MAX_COLS, device=z.device)[None, :] < end[:, None])).any(-1)).any()):
            raise ValueError("expected a contiguous nonempty column sequence")
        h, _ = self.gru(z)
        return self.head(h[torch.arange(len(h), device=h.device), end - 1]).reshape(mask.shape[:-1])
