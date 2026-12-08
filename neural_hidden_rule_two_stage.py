"""Opt-in hidden second stage over a frozen neural ordinal atom model.

Public inputs are demos/query only. Layout IDs route tensors; the learned
value head computes every transformation. No exact evaluator or full program
enumerator is used. Support is conservative over the learned atom evidence.
"""
from __future__ import annotations

import torch

from neural_hidden_rule_atom_inference import (
    ARMS, GUARDS, MAX_K, VALUE_CLASSES, VALUE_OFFSET, _bounded_int, _public_episode,
)
from neural_hidden_rule_atom_projection import _project

OUTER_LAYOUTS = ("identity", "sum", "difference", "reverse_difference")
OUTER_ARMS = (0, 0, 1, 4)
OUTER_GUARD_ID = 0


def _atom_call(model, points):
    g, v = model(points)
    n = len(points)
    if g.shape != (n, GUARDS) or v.shape != (n, GUARDS, ARMS, VALUE_CLASSES):
        raise ValueError("unexpected atom shape")
    if not torch.isfinite(g).all() or not torch.isfinite(v).all():
        raise ValueError("nonfinite atom logits")
    return g, v


def predict(model, episodes, *, enabled_outer="all", k=16, device=None,
            permute_demo_outputs=False):
    """Project possible answers for each outer layout and union the classes.

    k is an adapter parameter only. If the learned first stage is uncertain,
    putative finisher classes cannot discard a demo factor; unknown projected
    query factors contribute every class, as they do in one-stage projection.
    """
    if enabled_outer not in ("all", "identity"):
        raise ValueError("enabled_outer must be 'all' or 'identity'")
    if not _bounded_int(k, 1, MAX_K):
        raise ValueError("k must be integer in [1,32]")
    packets = [_public_episode(r, permute_demo_outputs) for r in episodes]
    if not packets:
        return []
    if device is None:
        device = next(iter(model.parameters()), torch.empty(0)).device
    flat = [p for pts, _, _ in packets for p in pts]
    with torch.inference_mode():
        points = torch.tensor(flat, dtype=torch.long, device=device)
        n = len(points)
        g, v = _atom_call(model, points)
        guard = g.float().sigmoid().cpu()
        first_confidence, first_classes = v.float().softmax(-1).max(dim=-1)
        del g, v

        # Reuse one learned forward for identity and all three non-identity
        # layouts: non-identity layouts differ only in the readout arm.
        centers = torch.arange(-VALUE_OFFSET, VALUE_OFFSET + 1, device=device)
        latent = centers.expand(n, -1)
        zeros = torch.zeros_like(latent)
        side = points[:, 2, None].expand_as(latent)
        inputs = [torch.stack((latent, zeros, zeros), -1)]
        if enabled_outer == "all":
            inputs.append(torch.stack((latent, side, side), -1))
        outer_points = torch.cat(inputs, dim=0).reshape(-1, 3)
        _, values = _atom_call(model, outer_points)
        arm_vectors = values[:, OUTER_GUARD_ID].reshape(
            len(inputs), n, VALUE_CLASSES, ARMS, VALUE_CLASSES)
        layout_count = 4 if enabled_outer == "all" else 1
        compound = []
        for j, arm in enumerate(OUTER_ARMS[:layout_count]):
            logits = arm_vectors[int(j != 0), :, :, arm]
            second_confidence, second_classes = logits.float().softmax(-1).max(dim=-1)
            rows = torch.arange(n, device=device)[:, None, None]
            # A low-confidence first arm cannot be made certain by a
            # high-confidence outer head; neither stage may hide uncertainty.
            stable = torch.minimum(first_confidence, second_confidence[rows, first_classes])
            composed = second_classes[rows, first_classes]
            compound.append((composed.cpu(), stable.cpu()))
        del values, arm_vectors

        offset, out = 0, []
        for pts, ys, changed in packets:
            end = offset + len(pts)
            union = set()
            layouts = {}
            y = torch.tensor(ys)
            for name, (c, p) in zip(OUTER_LAYOUTS, compound):
                ids, work = _project(guard[offset:end], c[offset:end], p[offset:end], y)
                layouts[name] = {**work, "support_answers": [a - VALUE_OFFSET for a in ids]}
                union.update(ids)
            ids = sorted(union)
            if not ids:
                status, answer, reason = "contradictory", None, "empty_learned_support"
            elif len(ids) == 1:
                status, answer, reason = "unique", ids[0]-VALUE_OFFSET, "singleton_learned_support"
            else:
                status, answer, reason = "ambiguous", None, "multiple_learned_query_classes"
            counters = ("demo_atom_match_checks", "branch_factor_admissibility_entries",
                        "distinct_arm_existence_checks", "query_factor_projection_entries",
                        "compatible_factor_entries", "supported_guard_count",
                        "unknown_query_factors")
            out.append({"status": status, "answer": answer, "candidates": [],
                        "diagnostics": {
                            **{key: sum(a[key] for a in layouts.values()) for key in counters},
                            "certificate": False, "reason": reason,
                            "enabled_outer": enabled_outer,
                            "outer_layouts": list(layouts),
                            "outer_layout_factors": layouts,
                            "outer_layouts_with_support": sum(bool(d["support_answers"])
                                                              for d in layouts.values()),
                            "support_class_ids": ids, "support_class_count": len(ids),
                            "support_answers": [a - VALUE_OFFSET for a in ids],
                            "guard_rows": GUARDS * layout_count, "atomic_guard_rows": GUARDS,
                            "full_program_expansions": 0, "heap_initial_heads": 0,
                            "candidate_pair_score_upper_bound": 0,
                            "model_forward_calls_per_batch": 2,
                            "model_points_in_batch": n + len(outer_points),
                            "model_points_this_episode": len(pts)*(1 + len(inputs)*VALUE_CLASSES),
                            "inner_points_in_batch": n,
                            "outer_points_in_batch": len(outer_points),
                            "outer_class_readouts_this_episode": len(pts)*layout_count*VALUE_CLASSES,
                            "requested_k_ignored": k,
                            "demo_outputs_permuted": bool(permute_demo_outputs),
                            "changed_demo_outputs": changed,
                        }})
            offset = end
        return out
