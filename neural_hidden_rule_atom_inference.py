"""Proposal-only compositional inference from learned guard/value atom logits.

No executable grammar or offline labels. Numerical class indices carry only the
published encoding, not arithmetic semantics. Predicted consistency is not proof.
"""
from __future__ import annotations

import heapq
import math

import torch

MAX_K = 32
GUARDS = 54
ARMS = 8
VALUE_CLASSES = 15
VALUE_OFFSET = 7
# Fixed before held evaluation. Do not infer uniqueness from these thresholds.
MIN_GUARD_CERTAINTY = .60
MIN_DEMO_GEOMEAN = .50
MIN_DEMO_PROB = .22
MIN_QUERY_PROB = .70
MIN_WIN_FRACTION = .80
NEAR_BEST_LOG_GAP = 1.5


def _bounded_int(a, lo, hi):
    return type(a) is int and lo <= a <= hi


def _point(p, bound=2):
    if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(
            _bounded_int(v, -bound, bound) for v in p):
        raise ValueError(f"expected three integers in [-{bound},{bound}]")
    return tuple(p)


def _public_episode(row, permute, bound=2):
    demos = row["demos"]
    if not 4 <= len(demos) <= 7:
        raise ValueError("expected 4–7 demonstrations")
    points, ys = [], []
    for x, y in demos:
        if not _bounded_int(y, -7, 7):
            raise ValueError("invalid observed class")
        points.append(_point(x, bound))
        ys.append(y + VALUE_OFFSET)
    if permute:
        # Fixed one-position rotation, preserving the observed value multiset.
        moved = ys[1:] + ys[:1]
        changed = sum(a != b for a, b in zip(moved, ys))
        ys = moved
    else:
        changed = 0
    return [*points, _point(row["query"], bound)], ys, changed


def _rank(guard, vals_log, y, k):
    """Separable exact top-K under the *learned hard-gated* evidence score.

    Heap entries are guard/true-arm streams, each walking false-arm ranks.
    At most 54×8 heads are inserted; only K complete candidates are consumed.
    """
    n = len(y)
    times = torch.arange(n)
    # T × guards × arms, where T is observed demos, not query.
    observed = vals_log[times, :, :, y]
    polarity = guard[:-1] >= .5
    plus = (observed * polarity.unsqueeze(-1)).sum(0)
    minus = (observed * (~polarity).unsqueeze(-1)).sum(0)
    false_order = torch.argsort(minus, dim=1, descending=True, stable=True).tolist()
    plus, minus = plus.tolist(), minus.tolist()
    heap = []
    def push(g, a, p):
        order = false_order[g]
        while p < ARMS and order[p] == a:
            p += 1
        if p < ARMS:
            b = order[p]
            heapq.heappush(heap, (-(plus[g][a] + minus[g][b]), g, a, b, p))
    for g in range(GUARDS):
        for a in range(ARMS):
            push(g, a, 0)
    heap_heads = len(heap)
    candidates = []
    preferred = guard[:, :].maximum(1 - guard)
    for _ in range(k):
        if not heap:
            break
        loss, g, a, b, pos = heapq.heappop(heap)
        # The model—not a host arithmetic rule—selects each active arm.
        pred_arm = torch.where(polarity[:, g], a, b)
        min_demo_prob = float(observed[times, g, pred_arm].min().exp())
        q_branch = bool(guard[-1, g] >= .5)
        q_logits = vals_log[-1, g, a if q_branch else b]
        best_prob, prediction = torch.max(q_logits, dim=0)
        candidate = {
            "guard": g, "true_arm": a, "false_arm": b,
            "joint_demo_log_likelihood": -loss,
            "demo_geomean_probability": math.exp(-loss / n),
            "min_demo_probability": min_demo_prob,
            "min_demo_guard_certainty": float(preferred[:-1, g].min()),
            "query_guard_certainty": float(preferred[-1, g]),
            "query_value_confidence": float(best_prob.exp()),
            "query_answer": int(prediction) - VALUE_OFFSET,
        }
        candidates.append(candidate)
        push(g, a, pos + 1)
    return candidates, heap_heads


def predict(model, episodes, *, k=16, device=None, permute_demo_outputs=False):
    """Return one diagnostic row per input, using a single model forward.

    Inputs must contain only 'query' and 'demos' for trustworthy isolation.
    Extra keys are ignored. Selection approximates version-space support and
    can both misclassify contradiction and miss real ambiguity at finite K.
    """
    if not _bounded_int(k, 1, MAX_K):
        raise ValueError("k must be integer in [1,32]")
    packets = [_public_episode(a, permute_demo_outputs) for a in episodes]
    if not packets:
        return []
    if device is None:
        device = next(iter(model.parameters()), torch.empty(0)).device
    flat = [p for points, _, _ in packets for p in points]
    with torch.inference_mode():
        guards, values = model(torch.tensor(flat, dtype=torch.long, device=device))
        if guards.shape != (len(flat), GUARDS) or values.shape != (
                len(flat), GUARDS, ARMS, VALUE_CLASSES):
            raise ValueError("unexpected atom shape")
        if not torch.isfinite(guards).all() or not torch.isfinite(values).all():
            raise ValueError("nonfinite atom logits")
        guards, values = guards.float().sigmoid().cpu(), values.float().log_softmax(-1).cpu()
        out, offset = [], 0
        for points, ys, changed in packets:
            stop = offset + len(points)
            candidates, heap_heads = _rank(
                guards[offset:stop], values[offset:stop], torch.tensor(ys), k)
            offset = stop
            fit = [c for c in candidates if
                   c["demo_geomean_probability"] >= MIN_DEMO_GEOMEAN and
                   c["min_demo_probability"] >= MIN_DEMO_PROB and
                   c["min_demo_guard_certainty"] >= MIN_GUARD_CERTAINTY]
            confident = []
            if fit:
                best = fit[0]["joint_demo_log_likelihood"]
                near = [c for c in fit
                        if best - c["joint_demo_log_likelihood"] <= NEAR_BEST_LOG_GAP]
                confident = [c for c in near
                             if c["query_value_confidence"] >= MIN_QUERY_PROB and
                             c["query_guard_certainty"] >= MIN_GUARD_CERTAINTY]
                weights = [math.exp(c["joint_demo_log_likelihood"]-best) for c in near]
                trusted = {id(c) for c in confident}
                bins = {}
                for c, w in zip(near, weights):
                    if id(c) in trusted:
                        a = c["query_answer"]
                        bins[a] = bins.get(a, 0.0) + w
                win = min(bins, key=lambda a: (-bins[a], a)) if bins else None
                fraction = bins[win] / sum(weights) if bins else 0.0
                status = "unique" if win is not None and fraction >= MIN_WIN_FRACTION else "ambiguous"
                answer = win if status == "unique" else None
            else:
                fraction, status, answer = 0.0, "contradictory", None
            out.append({"status": status, "answer": answer, "candidates": candidates,
                        "diagnostics": {
                           "certificate": False, "top_k": k,
                           "model_forward_calls_per_batch": 1,
                           "model_points_in_batch": len(flat),
                           "model_points_this_episode": len(points),
                           "guard_rows": GUARDS, "heap_initial_heads": heap_heads,
                           "full_program_expansions": len(candidates),
                           "candidate_pair_score_upper_bound": heap_heads + len(candidates),
                           "fit_candidates": len(fit), "trusted_query_candidates": len(confident),
                           "vote_fraction": fraction, "demo_outputs_permuted": bool(permute_demo_outputs),
                           "changed_demo_outputs": changed,
                           "thresholds": {"min_guard_certainty": MIN_GUARD_CERTAINTY,
                                          "min_demo_geomean": MIN_DEMO_GEOMEAN,
                                          "min_demo_prob": MIN_DEMO_PROB,
                                          "min_query_prob": MIN_QUERY_PROB,
                                          "min_vote_fraction": MIN_WIN_FRACTION,
                                          "near_best_log_gap": NEAR_BEST_LOG_GAP}}})
    return out
