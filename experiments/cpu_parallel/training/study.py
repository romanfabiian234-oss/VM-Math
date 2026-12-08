"""Train a one-way carry transducer with matched samples in two fixed orders."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

SEED = 23071
BATCH = 64
EPOCHS = 14
TRAIN_N = 4096


def create(lengths, n, rng, used, hard=False):
    records = []
    while len(records) < n:
        width = int(rng.choice(lengths))
        a = rng.integers(0, 10, width)
        b = rng.integers(0, 10, width)
        a[-1], b[-1] = rng.integers(1, 10, 2)
        if hard:
            start = int(rng.integers(0, 2))
            span = int(rng.integers(3, width - start + 1))
            b[start:start + span] = 9 - a[start:start + span]
            if start + span == width and b[-1] == 0:
                continue
            if b[start] == 9:
                continue
            b[start] += 1
        x, y = (sum(int(d) * 10 ** j for j, d in enumerate(z)) for z in (a, b))
        key = tuple(sorted((x, y)))
        if key in used:
            continue
        used.add(key)
        carry = run = longest = total = 0
        digits = []
        for u, v in zip(a, b, strict=True):
            s = int(u + v) + carry
            carry = s // 10
            digits.append(s % 10)
            total += carry
            run = run + 1 if carry else 0
            longest = max(run, longest)
        digits.append(carry)
        records.append((list(zip(a.tolist(), b.tolist(), strict=True)) + [(0, 0)],
                        digits, (width, longest, total), key))
    return records


def encode(rows, width):
    inp = np.zeros((len(rows), width, 2), dtype=np.int64)
    y = np.full((len(rows), width), -100, dtype=np.int64)
    for i, (args, digits, _, _) in enumerate(rows):
        inp[i, :len(args)] = args
        y[i, :len(digits)] = digits
    inp = torch.nn.functional.one_hot(torch.from_numpy(inp), 10).flatten(2).float()
    return inp, torch.from_numpy(y)


class CarryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.GRU(20, 40, batch_first=True)
        self.digit = nn.Linear(40, 10)

    def forward(self, x):
        z, _ = self.history(x)
        return self.digit(z)


def seal(rows):
    b = json.dumps([r[-1] for r in rows], separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()


def batches(rows, epoch, arm):
    random = np.random.default_rng(SEED + 100 + epoch)
    ids = random.permutation(len(rows)).tolist()
    if epoch < 7 and arm == "ordered":
        # Whole epochs use exactly the same items; ordering is the only switch.
        ids.sort(key=lambda i: (rows[i][2][1], rows[i][2][0], rows[i][2][2]))
    assert sorted(ids) == list(range(len(rows)))
    return [ids[j:j + BATCH] for j in range(0, len(ids), BATCH)]


@torch.inference_mode()
def measure(m, pair):
    x, y = pair
    observed = y != -100
    out = torch.cat([m(a).argmax(-1) for a in x.split(BATCH)])
    valid = out.eq(y) | ~observed
    return {"examples": len(y), "whole_correct": int(valid.all(1).sum()),
            "digits": int(observed.sum()), "digit_correct": int((valid & observed).sum())}


def train(arm, train_rows, held, epochs):
    torch.manual_seed(SEED)
    m = CarryNet()
    opt = torch.optim.AdamW(m.parameters(), lr=.004)
    x, y = encode(train_rows, 8)
    started, cpu = time.perf_counter(), time.process_time()
    progress = []
    for e in range(epochs):
        loss_sum = 0.
        for ids in batches(train_rows, e, arm):
            opt.zero_grad(set_to_none=True)
            z = m(x[ids])
            loss = nn.functional.cross_entropy(z.flatten(0, 1), y[ids].flatten())
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
        progress.append(round(loss_sum / (len(x)//BATCH), 7))
    return {"parameters": sum(p.numel() for p in m.parameters()),
            "updates": epochs * len(x)//BATCH,
            "loss_by_epoch": progress,
            "panels": {k: measure(m, panel) for k, panel in held.items()},
            "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu}


def run(out, smoke):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    used = set()
    r = np.random.default_rng(SEED)
    training = create((3, 4, 5, 6, 7), BATCH if smoke else TRAIN_N, r, used)
    n = 12 if smoke else 384
    panels = {"held_width": create((3, 4, 5, 6, 7), n, r, used),
              "longer": create((9, 10, 11), n, r, used),
              "long_carry": create((9, 10, 11), n, r, used, True)}
    held = {k: encode(v, 12) for k, v in panels.items()}
    result = {"study": "training_order_vs_mixed_carry", "seed": SEED, "threads": 1,
              "train_examples": len(training), "epochs": 1 if smoke else EPOCHS,
              "panel_hashes": {k: seal(v) for k, v in {"train": training, **panels}.items()},
              "arms": {arm: train(arm, training, held, 1 if smoke else EPOCHS)
                       for arm in ("mixed", "ordered")}}
    result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, sort_keys=True)
    (out / "result.tmp").write_text(serialized + "\n")
    (out / "result.tmp").replace(out / "result.json")
    print(serialized)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.out, a.smoke)
