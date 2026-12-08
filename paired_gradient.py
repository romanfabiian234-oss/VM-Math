"""Train-only weighting of two separately normalized supervised losses."""

import math

import torch

GROUP_PREFIXES = {
    "encoder": ("enc.", "emb."),
    "operation_and_operands": ("op.", "left.", "right.", "key.", "pair_link."),
}


def gradient_statistics(named, real, synthetic, *, by_group=False):
    """Measure detached dot products and norms, including singly used parameters."""
    totals = {"all": [0., 0., 0.]}
    if by_group:
        totals.update({name: [0., 0., 0.] for name in GROUP_PREFIXES})
    for (name, _), gx, gy in zip(named, real, synthetic, strict=True):
        x2 = float(gx.square().sum()) if gx is not None else 0.
        y2 = float(gy.square().sum()) if gy is not None else 0.
        dot = float((gx * gy).sum()) if gx is not None and gy is not None else 0.
        groups = ["all"] + [g for g, prefixes in GROUP_PREFIXES.items()
                            if by_group and name.startswith(prefixes)]
        for group in groups:
            acc = totals[group]
            acc[0] += x2
            acc[1] += y2
            acc[2] += dot
    return {g: {"real_norm": math.sqrt(x2), "synthetic_norm": math.sqrt(y2),
                "cos": dot / math.sqrt(x2 * y2) if x2 and y2 else None}
            for g, (x2, y2, dot) in totals.items()}


def synthetic_scale(real_norm, synthetic_norm, *, capped):
    if not all(math.isfinite(x) and x >= 0 for x in (real_norm, synthetic_norm)):
        raise FloatingPointError("invalid per-domain gradient norm")
    if not capped or synthetic_norm == 0 or synthetic_norm <= real_norm:
        return 1.
    return real_norm / synthetic_norm


def mixed_gradient(real, synthetic, scale):
    """Retain None for dormant parameters, matching AdamW's skip behavior."""
    if real is None and synthetic is None:
        return None
    if real is None:
        return synthetic * (.25 * scale)
    if synthetic is None:
        return real * .75
    return real.mul(.75).add_(synthetic, alpha=.25 * scale)


def set_domain_gradients(named, real_loss, synthetic_loss, *, capped, by_group=False):
    """Set gradients before the trainer's existing global gradient clip."""
    params = [p for _, p in named]
    real = torch.autograd.grad(real_loss, params, allow_unused=True)
    synthetic = torch.autograd.grad(synthetic_loss, params, allow_unused=True)
    stats = gradient_statistics(named, real, synthetic, by_group=by_group)
    all_stats = stats["all"]
    scale = synthetic_scale(all_stats["real_norm"], all_stats["synthetic_norm"], capped=capped)
    for (_, p), g, s in zip(named, real, synthetic, strict=True):
        p.grad = mixed_gradient(g, s, scale)
    return scale, stats
