"""Factorized neural support projection, not an exact version-space solver."""
from __future__ import annotations

import torch

from neural_hidden_rule_atom_inference import (
    ARMS, GUARDS, MAX_K, MIN_GUARD_CERTAINTY, MIN_QUERY_PROB,
    VALUE_CLASSES, VALUE_OFFSET, _bounded_int, _public_episode,
)


def _project(guard, classes, confidence, ys):
    """Intersect independent branch factors; project through unequal-arm edges.

    A confident mismatch under a confident guard is the only way to remove a
    factor. Unknown demo guards impose no constraint (an overapproximation
    relative to those learned labels); unknown query arms project all classes.
    """
    n = len(ys)
    observed = ys.view(n, 1, 1)
    predicted_matches = classes[:-1] == observed
    stable_value = confidence[:-1] >= MIN_QUERY_PROB
    mask_mismatch = stable_value & ~predicted_matches
    true_gate = guard >= MIN_GUARD_CERTAINTY
    false_gate = (1 - guard) >= MIN_GUARD_CERTAINTY
    true_ok = ~(mask_mismatch & true_gate[:-1, :, None]).any(dim=0)
    false_ok = ~(mask_mismatch & false_gate[:-1, :, None]).any(dim=0)

    # For each branch arm, an unequal arm on the opposite branch exists iff
    # opposite support cardinality minus its same-index entry is positive.
    true_size = true_ok.sum(dim=-1, keepdim=True)
    false_size = false_ok.sum(dim=-1, keepdim=True)
    true_live = true_ok & (false_size > false_ok.long())
    false_live = false_ok & (true_size > true_ok.long())
    true_q = true_live & ~false_gate[-1, :, None]
    false_q = false_live & ~true_gate[-1, :, None]
    projected = true_q | false_q
    confident_q = confidence[-1] >= MIN_QUERY_PROB
    unknown = projected & ~confident_q
    stable_seen = sorted(set(classes[-1][projected & confident_q].tolist()))
    ids = list(range(VALUE_CLASSES)) if bool(unknown.any()) else stable_seen
    return ids, {
        "supported_guard_count": int(true_live.any(dim=-1).sum()),
        "compatible_factor_entries": int(true_live.sum() + false_live.sum()),
        "admissible_true_factors": int(true_ok.sum()),
        "admissible_false_factors": int(false_ok.sum()),
        "projected_query_factors": int(projected.sum()),
        "unknown_query_factors": int(unknown.sum()),
        "unknown_demo_guards": int((~(true_gate[:-1] | false_gate[:-1])).sum()),
        "unknown_query_guards_with_support": int(
            (true_live.any(dim=-1) & ~(true_gate[-1] | false_gate[-1])).sum()),
        "uncertain_demo_arm_predictions": int((~stable_value).sum()),
        "demo_atom_match_checks": n * GUARDS * ARMS,
        "branch_factor_admissibility_entries": 2 * GUARDS * ARMS,
        "distinct_arm_existence_checks": 2 * GUARDS * ARMS,
        "query_factor_projection_entries": 2 * GUARDS * ARMS,
        "stable_query_classes": [a - VALUE_OFFSET for a in stable_seen],
    }


def predict(model, episodes, *, k=16, device=None, permute_demo_outputs=False, input_bound=2):
    """Drop-in adapter. k is validated but does not truncate the projection.

    statuses are only predictions. Contradictory means empty *estimated*
    support. An unknown query factor counts as every value, hence cannot
    cause a singleton acceptance. No list of triples is constructed.
    """
    if not _bounded_int(k, 1, MAX_K):
        raise ValueError("k must be integer in [1,32]")
    if type(input_bound) is not int or input_bound not in (2, 3):
        raise ValueError("only the trained radius 2 or explicit audit radius 3 is supported")
    packets = [_public_episode(a, permute_demo_outputs, input_bound) for a in episodes]
    if not packets:
        return []
    if device is None:
        device = next(iter(model.parameters()), torch.empty(0)).device
    flat = [p for pts, _, _ in packets for p in pts]
    with torch.inference_mode():
        guards, values = model(torch.tensor(flat, dtype=torch.long, device=device))
        if guards.shape != (len(flat), GUARDS) or values.shape != (
                len(flat), GUARDS, ARMS, VALUE_CLASSES):
            raise ValueError("unexpected atom shape")
        if not torch.isfinite(guards).all() or not torch.isfinite(values).all():
            raise ValueError("nonfinite atom logits")
        guard = guards.float().sigmoid().cpu()
        confidence, classes = values.float().softmax(-1).max(dim=-1)
        classes, confidence = classes.cpu(), confidence.cpu()
        offset, out = 0, []
        for pts, ys, changed in packets:
            end = offset + len(pts)
            ids, work = _project(guard[offset:end], classes[offset:end],
                                 confidence[offset:end], torch.tensor(ys))
            offset = end
            if not ids:
                status, answer, reason = "contradictory", None, "empty_learned_support"
            elif len(ids) == 1:
                status, answer, reason = "unique", ids[0] - VALUE_OFFSET, "singleton_learned_support"
            elif work["unknown_query_factors"]:
                status, answer, reason = "ambiguous", None, "uncertain_query_factor"
            else:
                status, answer, reason = "ambiguous", None, "multiple_learned_query_classes"
            out.append({"status": status, "answer": answer, "candidates": [],
                        "diagnostics": {**work,
                            "certificate": False,
                            "support_class_ids": ids,
                            "support_answers": [a - VALUE_OFFSET for a in ids],
                            "support_class_count": len(ids), "reason": reason,
                            "top_k": None, "requested_k_ignored": k,
                            "model_forward_calls_per_batch": 1,
                            "model_points_in_batch": len(flat),
                            "model_points_this_episode": len(pts),
                            "guard_rows": GUARDS,
                            "input_bound": input_bound, "heap_initial_heads": 0,
                            "full_program_expansions": 0,
                            "candidate_pair_score_upper_bound": 0,
                            "fit_candidates": None, "trusted_query_candidates": None,
                            "vote_fraction": None,
                            "demo_outputs_permuted": bool(permute_demo_outputs),
                            "changed_demo_outputs": changed,
                            "thresholds": {"min_guard_certainty": MIN_GUARD_CERTAINTY,
                                           "min_stable_value_confidence": MIN_QUERY_PROB}}})
    return out
