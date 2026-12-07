"""VM-Math v0: a from-scratch shared-depth neural planner and exact executor."""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

OPS = ("add", "sub", "rsub", "mul", "div", "rdiv")
WIDTH, HIDDEN, MAX_DEPTH = 512, 48, 3
NUM = r"(?<![\w.])-?\d{1,10}(?![\w.])"
START = re.compile(r"start\s+(?:at|with)\s+(-?\d{1,10})", re.I)


def parse(problem):
    """Read framing and operands, never infer operators or evaluate user expressions."""
    if len(problem) > 640:
        raise ValueError("input too long")
    pieces = [p.strip() for p in problem.strip().rstrip(".").split(";")]
    start = START.fullmatch(pieces[0])
    if not start or not 2 <= len(pieces) <= 7:
        raise ValueError("expected 'Start at <integer>; <step>; ...' (1–6 steps)")
    rows = []
    for clause in pieces[1:]:
        found = list(re.finditer(NUM, clause))
        if len(found) != 1 or sum(c.isdigit() for c in clause) != sum(c.isdigit() for c in found[0][0]):
            raise ValueError("every step must contain exactly one signed integer")
        operand = int(found[0][0])
        phrase = re.sub(NUM, " NUM ", clause)
        rows.append((phrase, operand))
    return int(start[1]), rows


def execute(initial, steps):
    a = Fraction(initial)
    for label, b in steps:
        if label == "add": a += b
        elif label == "sub": a -= b
        elif label == "rsub": a = b - a
        elif label == "mul": a *= b
        elif label == "div": a /= b
        elif label == "rdiv": a = b / a
        else: raise ValueError(f"unknown operation: {label}")
    return a


@functools.lru_cache(maxsize=4096)
def hashed(key):
    v = int.from_bytes(hashlib.blake2s(key.encode("utf-8"), digest_size=4).digest(), "little")
    return (v % WIDTH, -1 if v & (1 << 31) else 1)


@functools.lru_cache(maxsize=8192)
def features(phrase, style="ordered"):
    tokens = re.findall(r"[a-z]+", phrase.casefold())
    x = np.zeros(WIDTH, np.float32)
    def push(k, w=1.0):
        i, s = hashed(k)
        x[i] += s * w
    for t in tokens:
        push("w:" + t)
    if style == "ordered":
        tagged = ["^", *tokens, "$"]
        for a, b in zip(tagged, tagged[1:]):
            push("b:" + a + ":" + b)
        for j, t in enumerate(tokens):
            if t == "num":
                for w in tokens[:j]: push("left:" + w, .5)
                for w in tokens[j+1:]: push("right:" + w, .5)
            elif len(t) >= 3:
                word = f"^{t}$"
                for i in range(len(word)-2):
                    push("c:" + word[i:i+3], .25)
    return x / max(1.0, float(np.linalg.norm(x)))


def init(seed):
    rng = np.random.default_rng(seed)
    def w(d, h, scale=1.0):
        return rng.standard_normal((d, h), dtype=np.float32) * np.float32(scale / np.sqrt(d))
    return {"in": w(WIDTH, HIDDEN), "in_b": np.zeros(HIDDEN, np.float32),
            "rec": w(HIDDEN, HIDDEN, .6), "rec_b": np.zeros(HIDDEN, np.float32),
            "out": w(HIDDEN, len(OPS)), "out_b": np.zeros(len(OPS), np.float32)}


def prob(z):
    a = np.exp(z - z.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def forward(p, x, depth):
    a = x @ p["in"] + p["in_b"]
    h = np.tanh(a)
    states = [h]
    for _ in range(1, depth):
        h = np.tanh(a + h @ p["rec"] + p["rec_b"])
        states.append(h)
    return states, [prob(h @ p["out"] + p["out_b"]) for h in states]


def loss_grad(p, x, y, depth):
    states, qs = forward(p, x, depth)
    g = {k: np.zeros_like(v) for k, v in p.items()}
    ix = np.arange(len(y))
    loss = -np.log(np.maximum(qs[-1][ix, y], 1e-20)).mean()
    d_a = np.zeros_like(states[0])
    recurrent = np.zeros_like(states[0])
    # Auxiliary supervision at every depth makes early exits measurable.
    for i in range(depth - 1, -1, -1):
        z = qs[i].copy()
        z[ix, y] -= 1.0
        z /= (len(y) * depth)
        g["out"] += states[i].T @ z
        g["out_b"] += z.sum(axis=0)
        d = (z @ p["out"].T + recurrent) * (1.0 - states[i]**2)
        d_a += d
        if i:
            g["rec"] += states[i-1].T @ d
            g["rec_b"] += d.sum(axis=0)
            recurrent = d @ p["rec"].T
    g["in"] = x.T @ d_a
    g["in_b"] = d_a.sum(axis=0)
    return float(loss), g


def predict(p, x, depth, threshold=None):
    """Adaptive exits avoid recurrent computation for inactive rows."""
    if not 1 <= depth <= MAX_DEPTH:
        raise ValueError("depth outside the trained contract")
    n = len(x)
    labels = np.empty(n, dtype=np.int64)
    conf = np.empty(n, dtype=np.float32)
    counts = np.empty(n, dtype=np.int64)
    remaining = np.arange(n)
    a = x @ p["in"] + p["in_b"]
    h = np.tanh(a)
    for step in range(1, depth + 1):
        q = prob(h @ p["out"] + p["out_b"])
        top = q.argmax(1)
        score = q[np.arange(len(top)), top]
        done = np.ones(len(top), bool) if step == depth else (score >= threshold if threshold is not None else np.zeros(len(top), bool))
        idx = remaining[done]
        labels[idx], conf[idx], counts[idx] = top[done], score[done], step
        stay = ~done
        if not np.any(stay): break
        remaining, a, h = remaining[stay], a[stay], h[stay]
        h = np.tanh(a + h @ p["rec"] + p["rec_b"])
    return labels, conf, counts


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta.get("schema") != 1:
            raise ValueError("unsupported checkpoint schema")
        wanted = init(0)
        p = {k: archive[f"p_{k}"] for k in wanted}
    if any(v.shape != wanted[k].shape or v.dtype != np.float32 or not np.isfinite(v).all() for k,v in p.items()):
        raise ValueError("invalid checkpoint")
    return p, meta


def solve(problem, weights, threshold=None):
    p, meta = load_model(weights)
    start, rows = parse(problem)
    x = np.stack([features(s, meta["style"]) for s,_ in rows])
    labels, conf, counts = predict(p,x,meta["depth"],threshold)
    trace = [(OPS[i], row[1]) for i, row in zip(labels, rows)]
    return {"answer":str(execute(start,trace)), "program":trace,
            "confidence":[round(float(j), 5) for j in conf], "depth":counts.tolist()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("problem")
    cli.add_argument("--weights",type=Path,default=Path("checkpoints/recurrent.npz"))
    cli.add_argument("--exit-confidence",type=float)
    args = cli.parse_args()
    if args.exit_confidence is not None and not 0 <= args.exit_confidence <= 1:
        cli.error("exit confidence must be in [0,1]")
    try:
        print(json.dumps(solve(args.problem,args.weights,args.exit_confidence),indent=2))
    except (ValueError, ZeroDivisionError, OSError) as exc:
        cli.exit(2,f"Cannot solve: {exc}\n")
