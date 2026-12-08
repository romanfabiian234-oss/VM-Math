"""Interpretable pilot: weight sharing on unseen modular arithmetic chains."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

PRIME = 7
OPS = 2
MAX = 7
SEED = 90871


def make(n, seed, split, seen):
    rng = np.random.default_rng(seed)
    records = []
    while len(records) < n:
        length = int(rng.integers(2, 6)) if split == "train" else 5 if split in ("held", "iid") else 7
        ops = tuple(int(i) for i in rng.integers(0, OPS, length))
        repeated = length == 5 and ops[:3] == ops[2:]
        if (split == "held" and not repeated) or (split in ("train", "iid") and repeated):
            continue
        args = tuple(int(i) for i in rng.integers(0, PRIME, length + 1))
        key = ops, args
        if key in seen:
            continue
        seen.add(key)
        # Numerical labels are never presented as features.
        answer = args[0]
        for op, arg in zip(ops, args[1:], strict=True):
            answer = ((answer + arg) if op == 0 else (answer * arg)) % PRIME
        cmd = [op * PRIME + arg + 1 for op, arg in zip(ops, args[1:], strict=True)]
        records.append([args[0], *cmd, *([0] * (MAX - length)), answer])
    return torch.tensor(records, dtype=torch.long)


class Solver(nn.Module):
    def __init__(self, width, shared):
        super().__init__()
        self.literal = nn.Embedding(PRIME, width)
        self.command = nn.Embedding(OPS * PRIME + 1, 16, padding_idx=0)
        self.cells = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 16, width), nn.Tanh(), nn.Linear(width, width))
            for _ in range(1 if shared else MAX)
        )
        self.shared = shared
        self.answer = nn.Linear(width, PRIME)

    def forward(self, x):
        hidden = self.literal(x[:, 0])
        command = x[:, 1:]
        emb = self.command(command)
        for i in range(x.shape[1] - 1):
            residual = self.cells[0 if self.shared else i](torch.cat((hidden, emb[:, i]), dim=-1))
            hidden = hidden + residual * command[:, i, None].ne(0)
        return self.answer(hidden)


@torch.inference_mode()
def count(model, data):
    right = 0
    for rows in data.split(256):
        right += int((model(rows[:, :-1]).argmax(-1) == rows[:, -1]).sum())
    return {"correct": right, "total": len(data)}


def train(shared, train_data, panels, updates):
    # Widths match active training parameter budgets within 10%; extra untied
    # depth slots exist for the extrapolation stress test, but are untrained.
    torch.manual_seed(SEED)
    model = Solver(64 if shared else 26, shared)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = np.random.default_rng(SEED + 1)
    health = []
    for step in range(updates):
        idx = rng.integers(0, len(train_data), size=96)
        b = train_data[idx]
        optimizer.zero_grad(set_to_none=True)
        pred = model(b[:, :6])  # initial literal followed by up to 5 operators
        loss = nn.functional.cross_entropy(pred, b[:, -1])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (0, updates - 1):
            health.append(round(float(loss.detach()), 6))
    params = sum(p.numel() for p in model.parameters())
    active_params = params - sum(p.numel() for c in model.cells[5:] for p in c.parameters())
    return {
        "parameters_total": params,
        "parameters_active_in_train": active_params,
        "train_loss_first_last": health,
        "evaluation": {key: count(model, value) for key, value in panels.items()},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--smoke", action="store_true")
    arg = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seen = set()
    train_data = make(24 if arg.smoke else 5500, SEED, "train", seen)
    tests = {label: make(12 if arg.smoke else 512, SEED + i, label, seen)
             for i, label in enumerate(("iid", "held", "longer"), 1)}
    updates = 3 if arg.smoke else 1750
    started = time.perf_counter()
    cpu_started = time.process_time()
    summary = {
        "schema": "vm-math-architecture/1",
        "seed": SEED,
        "threads": 1,
        "updates_per_model": updates,
        "training_examples": len(train_data),
        "panel_hashes": {key: hashlib.sha256(t.numpy().tobytes()).hexdigest() for key, t in tests.items()},
        "models": {
            "recurrent_shared": train(True, train_data, tests, updates),
            "feed_forward_untied": train(False, train_data, tests, updates),
        },
        "uniform_guess_chance": 1 / PRIME,
        "training_mode_baseline": {key: {"correct": int((t[:, -1] == train_data[:, -1].mode().values).sum()),
                                         "total": len(t)} for key, t in tests.items()},
    }
    summary["elapsed_sec"] = round(time.perf_counter() - started, 6)
    summary["cpu_sec"] = round(time.process_time() - cpu_started, 6)
    summary["max_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)
    arg.output.mkdir(parents=True, exist_ok=True)
    tmp = arg.output / "summary.json.tmp"
    out = arg.output / "summary.json"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    tmp.replace(out)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
