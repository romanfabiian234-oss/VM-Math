"""Tiny matched neural policies for oriented inverse algebra routes.

Inputs are typed operation and variable-child side, ordered outermost to
innermost. Outputs are route IDs only, not values or proposed certificates.
"""

import argparse
from hashlib import sha256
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


ARMS = ("local", "context")
WIDTH = 12
# Training labels only. Rows add/subtract/multiply/divide; columns variable
# on left/right. Routes: y+k, y-k, k-y, y*k, y/k, k/y.
ROUTES = ((1, 1), (0, 2), (4, 4), (3, 5))


class InversePolicy(nn.Module):
    def __init__(self, arm="local"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown inverse policy arm")
        self.arm = arm
        self.update = nn.GRUCell(6, WIDTH)
        self.head = nn.Linear(WIDTH, 6)
        self.initial = nn.Parameter(torch.randn(WIDTH) * .05)

    def forward(self, op, side):
        if (op.shape != side.shape or op.ndim != 2 or not 1 <= op.shape[1] <= 64
                or op.dtype != torch.long or side.dtype != torch.long):
            raise ValueError("expected [batch,time] long tensors for op and side")
        x = torch.cat((F.one_hot(op, 4), F.one_hot(side, 2)), dim=-1).to(self.head.weight.dtype)
        start = self.initial[None].expand(len(x), -1)
        if self.arm == "local":
            # Mathematically the same shared cell with shared initial state at every step.
            return self.head(self.update(x.flatten(0, 1), start.repeat_interleave(x.shape[1], dim=0))).reshape(
                len(x), x.shape[1], 6)
        h = start
        z = []
        for j in range(x.shape[1]):
            h = self.update(x[:, j], h)
            z.append(self.head(h))
        return torch.stack(z, dim=1)


def load_policy(path):
    path = Path(path)
    values, meta = public_model(path)
    if meta.get("schema") != "vm_inverse_policy_v1" or meta.get("hidden") != WIDTH:
        raise ValueError("unsupported inverse policy weights")
    model = InversePolicy(meta["arm"])
    model.load_state_dict(values)
    return model.eval(), meta


@torch.inference_mode()
def predict_routes(model, path):
    """Predict one typed path without consulting the training rule or a solver."""
    path = list(path)
    if not path:
        return []
    if len(path) > 64 or any(
        not isinstance(z, (tuple, list)) or len(z) != 2
        or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in z)
        or not 0 <= z[0] < 4 or not 0 <= z[1] < 2 for z in path
    ):
        raise ValueError("invalid inverse path")
    x = torch.tensor(path, dtype=torch.long, device=model.head.weight.device)
    return model(x[:, 0][None], x[:, 1][None]).argmax(-1)[0].tolist()


def _training_batch(seed, step, count):
    rng = np.random.default_rng(np.random.SeedSequence([104582761, seed, step]))
    # Both arms train on the same short schedules. Evaluation supplies separate
    # composed algebra examples and long paths, not extra generated fit rows.
    length = 1 + (step - 1) % 3
    op = rng.integers(0, 4, size=(count, length), dtype=np.int64)
    side = rng.integers(0, 2, size=(count, length), dtype=np.int64)
    # Never show the two difficult orientations adjacent, in either order.
    # Reject whole paths rather than replacing a particular operator/side.
    while True:
        sub, div = (op == 1) & (side == 1), (op == 3) & (side == 1)
        reject = ((sub[:, :-1] & div[:, 1:]) | (div[:, :-1] & sub[:, 1:])).any(axis=1)
        count_rejected = int(reject.sum())
        if not count_rejected:
            break
        op[reject] = rng.integers(0, 4, size=(count_rejected, length), dtype=np.int64)
        side[reject] = rng.integers(0, 2, size=(count_rejected, length), dtype=np.int64)
    routes = np.asarray(ROUTES, dtype=np.int64)[op, side]
    return tuple(torch.from_numpy(z) for z in (op, side, routes))


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _npz(path, info, model):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(info, sort_keys=True, allow_nan=False)),
                            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    tmp.replace(path)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    wall_start, cpu_start = perf_counter(), process_time()
    torch.manual_seed(a.seed)
    model = InversePolicy(a.arm)
    contract = dict(schema="vm_inverse_policy_v1", seed=a.seed, arm=a.arm, steps=a.steps,
                    threads=a.threads, hidden=WIDTH, batch_size=48, lr=.014, weight_decay=.01,
                    max_fit_path=3, held_adjacencies=[[[1,1],[3,1]], [[3,1],[1,1]]], code_sha256=_sha(Path(__file__)),
                    supervision_sha256=sha256(json.dumps(ROUTES, separators=(",", ":")).encode()).hexdigest(),
                    initialization_sha256=sha256(b"".join(
                        v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest(),
                    parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=contract["lr"], weight_decay=contract["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    resume = a.out / "resume.pt"
    if a.resume:
        z = torch.load(resume, map_location="cpu", weights_only=True)
        if z["contract"] != contract or type(z["step"]) is not int or not 0 < z["step"] <= a.steps:
            raise ValueError("changed inverse-policy resume contract")
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["optimizer"])
        old, history = z["step"], z["history"]
    else:
        if resume.exists():
            raise FileExistsError(resume)
        old, history = 0, []
    cpu_prior = sum(x["cpu_seconds"] for x in history)
    wall_prior = sum(x["wall_seconds"] for x in history)
    chunk_cpu, chunk_wall = cpu_start, wall_start
    fit_correct = fit_count = 0
    positional_correct = np.zeros(3, dtype=np.int64)
    positional_count = np.zeros(3, dtype=np.int64)
    predicted_routes = np.zeros(6, dtype=np.int64)
    target_routes = np.zeros(6, dtype=np.int64)
    model.train()
    for step in range(old + 1, a.steps + 1):
        op, side, route = _training_batch(a.seed, step, contract["batch_size"])
        scores = model(op, side)
        loss = F.cross_entropy(scores.flatten(0, 1), route.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        predicted = scores.detach().argmax(-1)
        good = predicted == route
        length = route.shape[1]
        fit_correct += int(good.sum())
        positional_correct[:length] += good.sum(0).numpy()
        positional_count[:length] += len(route)
        predicted_routes += torch.bincount(predicted.flatten(), minlength=6).numpy()
        target_routes += torch.bincount(route.flatten(), minlength=6).numpy()
        fit_count += route.numel()
        if step % 75 == 0 or step == a.steps:
            point_cpu, point_wall = process_time(), perf_counter()
            history.append(dict(step=step, loss=float(loss.detach()), correct=fit_correct, count=fit_count,
                                positional_correct=positional_correct.tolist(), positional_count=positional_count.tolist(),
                                predicted_routes=predicted_routes.tolist(), target_routes=target_routes.tolist(),
                                route_diversity=int(np.count_nonzero(predicted_routes)),
                                cpu_seconds=point_cpu-chunk_cpu, wall_seconds=point_wall-chunk_wall))
            save(resume, dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                              contract=contract, history=history))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            chunk_cpu, chunk_wall = point_cpu, point_wall
            fit_correct = fit_count = 0
            positional_correct.fill(0)
            positional_count.fill(0)
            predicted_routes.fill(0)
            target_routes.fill(0)
    weights = a.out / "weights.npz"
    _npz(weights, contract, model)
    cpu, wall = process_time() - cpu_start, perf_counter() - wall_start
    result = dict(config=contract, starting_step=old, steps=a.steps, history=history,
                  weights_sha256=_sha(weights), cpu_seconds=cpu_prior + cpu, wall_seconds=wall_prior + wall,
                  segment_cpu_seconds=cpu, segment_wall_seconds=wall,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    p = commands.add_parser("fit")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--threads", type=int, choices=(1, 2), default=1)
    p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31 or not 1 <= args.steps <= 650:
        parser.error("bounded CPU local fit only")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
