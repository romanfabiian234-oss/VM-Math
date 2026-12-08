"""Train neural primitive decoders; never execute the symbolic primitives in forward."""

import argparse
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model

SCHEMA = "vm-hidden-rule-atoms-v1"
CLASSES = tuple(range(-7, 8))
BATCH = 24
ROLES = tuple(permutations(range(3)))
# Architecture IDs only: physical input order and operation/relational tags.
# No comparison, addition/subtraction, or answer lookup is encoded.
GUARD_DESCRIPTORS = tuple(
    (role, int(subtract), int(use_zero), relation)
    for role, (i, j, _) in enumerate(ROLES)
    for subtract in (False, True) if subtract or i < j
    for use_zero in (True, False)
    for relation in range(3)
)
# Role inputs 0–2 or fixed literal tokens 3=+1, 4=−1. Operators
# are learned input IDs, not executable instructions.
ARM_DESCRIPTORS = ((0, 2, 0), (0, 2, 1), (1, 2, 0), (1, 2, 1),
                   (1, 0, 1), (2, 3, 0), (3, 2, 1), (0, 4, 0))


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(blob):
    return sha256(blob).hexdigest()


class AtomicRuleModel(nn.Module):
    """Learning is shared across physical role permutations and primitive IDs."""

    def __init__(self):
        super().__init__()
        for name, values in (("roles", ROLES), ("guards", GUARD_DESCRIPTORS),
                             ("arms", ARM_DESCRIPTORS)):
            self.register_buffer(name, torch.tensor(values), persistent=False)
        self.number = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 16))
        self.guard_op = nn.Embedding(2, 6)
        self.guard_rhs = nn.Embedding(2, 4)
        self.guard_relation = nn.Embedding(3, 6)
        self.arm_op = nn.Embedding(2, 6)
        self.guard_model = nn.Sequential(nn.Linear(16 * 3 + 16, 40), nn.Tanh(),
                                         nn.Linear(40, 32), nn.Tanh(), nn.Linear(32, 1))
        self.value_model = nn.Sequential(nn.Linear(16 * 2 + 6, 40), nn.Tanh(),
                                         nn.Linear(40, 32), nn.Tanh(), nn.Linear(32, len(CLASSES)))

    def _number(self, n):
        frac = n.to(self.number[0].weight.dtype) / 4
        bits = ((n.abs()[..., None] >> torch.arange(4, -1, -1, device=n.device)) & 1)
        feature = torch.cat((frac[..., None], frac.abs()[..., None],
                             (n < 0)[..., None], (n == 0)[..., None], bits), dim=-1)
        return self.number(feature.to(frac.dtype))

    def forward(self, points):
        """Integer tensor [B,3]; returns guard and value logits without labels."""
        if points.ndim != 2 or points.shape[-1] != 3 or points.dtype != torch.long:
            raise ValueError("points must be a LongTensor[B,3]")
        n = self._number(points)
        ordered = n[:, self.roles]  # [B,6,3,16]
        g_role, g_op, g_rhs, g_relation = self.guards.unbind(1)
        g_tag = torch.cat((self.guard_op(g_op), self.guard_rhs(g_rhs),
                           self.guard_relation(g_relation)), -1)
        guard_input = torch.cat((ordered[:, g_role].flatten(-2),
                                 g_tag[None].expand(len(points), -1, -1)), -1)
        guard_scores = self.guard_model(guard_input).squeeze(-1)
        literal = self._number(points.new_tensor([1, -1]))[None, None]
        operands = torch.cat((ordered, literal.expand(len(points), len(ROLES), -1, -1)), -2)
        first, second, op = self.arms.unbind(1)
        op_tag = self.arm_op(op)[None, None].expand(len(points), len(ROLES), -1, -1)
        value_input = torch.cat((operands[:, :, first], operands[:, :, second], op_tag), -1)
        # Eight arm values depend only on the physical role permutation, not
        # the operator/relation in the guard. Reuse predictions in that case.
        value_scores = self.value_model(value_input)[:, g_role]
        return guard_scores, value_scores


def load_model(path):
    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("values") != list(CLASSES):
        raise ValueError("invalid atom decoder checkpoint")
    model = AtomicRuleModel()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def _checked_data(raw_points, labels):
    raw = np.asarray(raw_points)
    if (raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 8 or raw.dtype.kind not in "iu"
            or np.any(raw < -2) or np.any(raw > 2)
            or len(set(map(tuple, raw))) != len(raw)):
        raise ValueError("expected unique bounded observed TRAIN coordinates")
    truth, values = map(np.asarray, labels)
    if (truth.shape != (len(raw), 54) or truth.dtype.kind not in "bui"
            or np.any((truth != 0) & (truth != 1))
            or values.shape != (len(raw), 54, 8) or values.dtype.kind not in "ui"
            or np.any((values < 0) | (values >= len(CLASSES)))):
        raise ValueError("unexpected atom labels")
    g_roles = np.array(GUARD_DESCRIPTORS)[:, 0]
    representative = [np.flatnonzero(g_roles == role)[0] for role in range(len(ROLES))]
    distinct = values[:, representative]
    if not np.array_equal(distinct[:, g_roles], values):
        raise ValueError("value supervision depends on guard beyond role permutation")
    return tuple(torch.from_numpy(z) for z in
                 (raw.astype(np.int64), truth.astype(np.float32), values.astype(np.int64)))


@torch.inference_mode()
def _audit_coordinates(model, points):
    """After-fit diagnostic using the separately written exact catalog executor."""
    from vm_hidden_rule_program_data import _routes

    references = [[_routes(g, point) for g in range(54)] for point in points]
    truth = [[int(flag) for flag, _ in row] for row in references]
    values = [[[v - CLASSES[0] for v in arms] for _, arms in row] for row in references]
    x, expected_g, expected_v = _checked_data(points, (truth, values))
    model.eval()
    exact_g = exact_v = strict_rows = 0
    for p, g, v in zip(x.split(BATCH), expected_g.split(BATCH), expected_v.split(BATCH), strict=True):
        guard, value = model(p)
        if (guard.shape != g.shape or value.shape != (*v.shape, len(CLASSES))
                or not torch.isfinite(guard).all() or not torch.isfinite(value).all()):
            raise ValueError("audit logits violate exact shape or finiteness")
        hit_g = (guard > 0) == g.bool()
        hit_v = value.argmax(-1) == v
        exact_g += int(hit_g.sum())
        exact_v += int(hit_v.sum())
        strict_rows += int((hit_g.all(-1) & hit_v.flatten(1).all(-1)).sum())
    return dict(points=len(x), points_sha256=_sha(_json(x.tolist())),
                guard_exact=exact_g, guard_total=expected_g.numel(),
                value_exact=exact_v, value_total=expected_v.numel(),
                all_atoms_exact_on_point=strict_rows)


def fit(a):
    import vm_hidden_rule_atoms_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0, w0 = process_time(), perf_counter()
    cube = tuple(product(range(-2, 3), repeat=3))
    expected = tuple(p for p in cube if not a.exclude_shell or max(map(abs, p)) < 2)
    raw = tuple(corpus.training_points(a.seed, exclude_shell=a.exclude_shell))
    if set(raw) != set(expected) or len(raw) != len(expected):
        raise ValueError("unexpected TRAIN cube coverage")
    x, guards, values = _checked_data(raw, corpus.labels(raw))

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([501331, a.seed, step])).integers(
            0, len(x), BATCH
        )

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = AtomicRuleModel()
    value_bins, value_counts = np.unique(values.numpy(), return_counts=True)
    coverage = dict(points=len(x), cube_points=len(cube), cube_unseen=len(cube)-len(x),
                    split="interior-only" if a.exclude_shell else "full-cube", guard_targets=guards.numel(), value_targets=values.numel(),
                    positive_guard_targets=int(guards.sum()),
                    value_histogram={str(int(k + CLASSES[0])): int(v)
                                     for k, v in zip(value_bins, value_counts, strict=True)})
    cfg = dict(schema=SCHEMA, seed=a.seed, steps=a.steps, threads=a.threads, batch_size=BATCH,
               lr=.003, weight_decay=.01, values=list(CLASSES), coverage=coverage,
               exclude_shell=a.exclude_shell,
               data_sha256=_sha(_json(x.tolist())),
               targets_sha256=_sha(guards.numpy().astype("<f4").tobytes()
                                   + values.numpy().astype("<i8").tobytes()),
               order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               initial_sha256=_sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["contract"] != cfg or not 0 < prior["step"] <= a.steps:
            raise ValueError("changed atom fit contract")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        start, history = prior["step"], prior["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    t, w = t0, w0
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        expected_g, expected_v = guards[idx], values[idx]
        g, v = model(x[idx])
        guard_loss = F.binary_cross_entropy_with_logits(g, expected_g)
        value_loss = F.cross_entropy(v.flatten(0, -2), expected_v.flatten())
        loss = guard_loss + value_loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite supervised atom loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), guard_loss=float(guard_loss.detach()),
                                value_loss=float(value_loss.detach()),
                                guard_exact=int(((g > 0) == expected_g.bool()).sum()),
                                guard_total=g.numel(), value_exact=int((v.argmax(-1) == expected_v).sum()),
                                value_total=expected_v.numel(), segment_cpu=ct-t, segment_wall=cw-w))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            t, w = ct, cw
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    seen = _audit_coordinates(model, raw)
    unseen = (_audit_coordinates(model, tuple(p for p in cube if max(map(abs, p)) == 2))
              if a.exclude_shell else None)
    result = dict(config=cfg, results={**coverage, "seen_atom_audit": seen, "unseen_shell_atom_audit": unseen}, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-t0,
                  wall_seconds=prior_wall+perf_counter()-w0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(37, 83), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exclude-shell", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1200:
        parser.error("bounded atom TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
