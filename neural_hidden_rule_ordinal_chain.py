"""Opt-in ordinal atom execution of a supplied, known conditional chain.

Model weights are never changed. Descriptors route features only, and no
executable arithmetic grammar or target-answer data enters the runtime.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping

import torch
from torch.nn import functional as F

DECODERS = {"fixed": 7, "wide": 31, "continuous": 31}
PUBLIC_MAGNITUDE = 31
MAX_STEPS = 64
MIN_GUARD_CONFIDENCE = .60
MIN_VALUE_CONFIDENCE = .50


def _int(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def _parse(steps):
    if not isinstance(steps, (list, tuple)) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError("chain must contain 1–64 steps")
    parsed = []
    for step in steps:
        if isinstance(step, Mapping):
            try:
                operands = step["operands"]
                if not isinstance(operands, (list, tuple)) or len(operands) != 2:
                    raise ValueError("expected exactly two operands")
                vals = step["guard"], step["true_arm"], step["false_arm"], *operands
            except KeyError as e:
                raise ValueError("step is missing required public fields") from e
        else:
            vals = step
        if not isinstance(vals, (list, tuple)) or len(vals) != 5:
            raise ValueError("invalid chain instruction")
        g, a, b, p, q = vals
        if not (_int(g, 0, 53) and _int(a, 0, 7) and _int(b, 0, 7) and a != b):
            raise ValueError("invalid guard or unequal-arm IDs required")
        if not all(_int(x, -PUBLIC_MAGNITUDE, PUBLIC_MAGNITUDE) for x in (p, q)):
            raise ValueError("external operands must be integers in [-31,31]")
        parsed.append((g, a, b, p, q))
    return parsed


def _gate(model, point, guard_id):
    # Same learned affine / threshold geometry and feature routing as forward.
    role, op, rhs, relation = model.guards[guard_id].unbind()
    x = point[model.roles[role]]
    left = model.guard_affine(op)
    right = model.right_affine(rhs)
    margin = (x[:2] * left[:2]).sum() + left[2]
    margin = margin + x[2] * right[0] + right[1]
    relative = margin - model.threshold_center[relation]
    scale = F.softplus(model.guard_scale[relation]) + .05
    band = F.softplus(model.threshold_width[relation])
    logit = torch.where(relation == 2, band - (relative.square()+1e-4).sqrt(), relative) * scale
    return x, logit


def _center(model, x, selected_arm):
    # Same learned arm ID geometry, including architectural literal tokens.
    first, second, op = model.arms[selected_arm].unbind()
    operands = torch.cat((x, x.new_tensor([1, -1])))
    affine = model.value_affine(op)
    center = operands[first] * affine[0] + operands[second] * affine[1] + affine[2]
    return center, F.softplus(model.ordinal_scale[op]) + .05


def execute(model, initial, steps, *, decoder="fixed",
            min_guard_confidence=MIN_GUARD_CONFIDENCE,
            min_value_confidence=MIN_VALUE_CONFIDENCE):
    """Execute only public program/initial data, preserving partial traces.

    Wider centers retain the fitted distance logits. Reject latent centers
    outside the decoder's half-step endpoints, rather than clamp to an edge.
    Continuous mode is explicitly separate: same learned gate receives the
    unrounded successful latent, while observables remain ordinal predictions.
    """
    start, cpu = time.perf_counter(), time.process_time()
    trace = []
    counts = {"learned_guard_evaluations": 0, "learned_arm_evaluations": 0,
              "learned_step_dispatches": 0, "public_full_forward_calls": 0,
              "ordinal_candidate_scores": 0}

    def finish(status, why, answer=None):
        return {"status": status, "answer": answer, "trace": trace,
                "stop_reason": why, "decoder": decoder,
                "declared_output_range": [-DECODERS[decoder], DECODERS[decoder]]
                    if decoder in DECODERS else None,
                "model_calls": counts["learned_step_dispatches"], **counts,
                "wall_seconds": time.perf_counter()-start,
                "cpu_seconds": time.process_time()-cpu,
                "certificate": False}

    if not isinstance(decoder, str) or decoder not in DECODERS:
        # Avoid mapping lookup on malformed/unhashable decoder.
        decoder = None
        return finish("invalid", "unknown_decoder")
    if (type(min_guard_confidence) not in (int, float)
            or type(min_value_confidence) not in (int, float)
            or not .5 <= min_guard_confidence <= 1 or not 0 <= min_value_confidence <= 1):
        return finish("invalid", "invalid_confidence_threshold")
    if not _int(initial, -PUBLIC_MAGNITUDE, PUBLIC_MAGNITUDE):
        return finish("invalid", "initial_not_in_public_range")
    try:
        program = _parse(steps)
    except ValueError as e:
        return finish("invalid", str(e))

    dtype, device = model.value_affine.weight.dtype, model.value_affine.weight.device
    cap = DECODERS[decoder]
    if abs(initial) > cap:
        return finish("overflow", "initial_outside_decoder_range")
    classes = torch.arange(-cap, cap+1, device=device, dtype=dtype)
    state = initial
    with torch.inference_mode():
        for ix, (g, a, b, p, q) in enumerate(program):
            point = torch.tensor([state, p, q], device=device, dtype=dtype)
            info = {"index": ix, "guard": g, "true_arm": a, "false_arm": b,
                    "operands": [p, q], "state_before": state}
            trace.append(info)
            x, guard_logit = _gate(model, point, g)
            counts["learned_guard_evaluations"] += 1
            counts["learned_step_dispatches"] += 1
            score = float(guard_logit)
            if not math.isfinite(score):
                return finish("uncertain", "nonfinite_guard_logit")
            prob = float(guard_logit.sigmoid())
            certainty = max(prob, 1-prob)
            branch = score >= 0
            arm = a if branch else b
            info.update(guard_logit=score, guard_true_probability=prob,
                        guard_confidence=certainty, branch=branch, selected_arm=arm)
            if certainty < min_guard_confidence:
                return finish("uncertain", "low_guard_confidence")
            center, scale = _center(model, x, arm)
            counts["learned_arm_evaluations"] += 1
            z = float(center)
            if not math.isfinite(z) or not math.isfinite(float(scale)):
                return finish("uncertain", "nonfinite_ordinal_geometry")
            info.update(latent_center=z, ordinal_scale=float(scale))
            # Boundary points exactly half a class away are conservatively
            # refused because external continuation has no observed class.
            if z <= -cap-.5 or z >= cap+.5:
                return finish("overflow", "latent_outside_decoder_range")
            scores = -(center-classes).square()*scale
            counts["ordinal_candidate_scores"] += len(classes)
            confidence, label = scores.softmax(0).max(0)
            prediction, probability = int(label)-cap, float(confidence)
            info.update(predicted_value=prediction, value_confidence=probability)
            if probability < min_value_confidence:
                return finish("uncertain", "low_value_confidence")
            state = z if decoder == "continuous" else prediction
            info["state_after"] = state
        return finish("ok", "program_complete", trace[-1]["predicted_value"])
