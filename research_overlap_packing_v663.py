"""Exact threshold of a monotone finite-population OR event given typed groups."""
import argparse
import itertools
import math
import random
from pathlib import Path
from experiment_queue import atomic


def packing(pop, caps):
    if any(c < 0 for c in caps):
        return -1, ()
    zero = (0,) * len(caps)
    states = {zero: (0, ())}
    for mask, count in pop:
        hit = [i for i in range(len(caps)) if mask & (1 << i)]
        next_states = {}
        for load, (total, witness) in states.items():
            room = min((caps[i] - load[i] for i in hit), default=count)
            # Free atoms can be saturated; no other state is changed.
            choices = range(min(count, room) + 1) if hit else (count,)
            for q in choices:
                target = tuple(s + (q if mask & (1 << i) else 0)
                               for i, s in enumerate(load))
                old = next_states.get(target)
                if old is None or old[0] < total + q:
                    next_states[target] = (total + q, witness + (q,))
        states = next_states
    return max(states.values())


def threshold(pop, goals):
    total = sum(n for _, n in pop)
    size, witness = packing(pop, tuple(r - 1 for r in goals))
    return (size + 1 if size < total else None), witness


def subsets(pop):
    masks = [m for m, n in pop for _ in range(n)]
    for indices in itertools.product((False, True), repeat=len(masks)):
        yield tuple(m for m, chosen in zip(masks, indices) if chosen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--threads', type=int)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rng = random.Random(663)
    checked = impossible = naive_disagrees = zero = 0
    for _ in range(1200):
        g = rng.randint(1, 4)
        raw = [rng.randrange(1 << g) for _ in range(rng.randrange(10))]
        pop = tuple((m, raw.count(m)) for m in sorted(set(raw)))
        goals = tuple(rng.randint(0, 5) for _ in range(g))
        got, witness = threshold(pop, goals)
        adverse = [len(selected) for selected in subsets(pop)
                   if all(sum(bool(m & (1 << i)) for m in selected) < r
                          for i, r in enumerate(goals))]
        expected = max(adverse, default=-1) + 1
        if expected > len(raw):
            expected = None
        assert got == expected, (pop, goals, got, expected)
        if got != 0:
            assert len(witness) == len(pop)
            assert all(0 <= q <= n for q, (_, n) in zip(witness, pop))
            assert all(sum(q for q, (m, _) in zip(witness, pop) if m & (1 << i)) < r
                       for i, r in enumerate(goals))
            assert sum(witness) == (len(raw) if got is None else got - 1)
        impossible += got is None
        zero += got == 0
        naive_disagrees += got != (min(len(raw), sum(max(r - 1, 0) for r in goals)) + 1)
        checked += 1
    triangle = threshold(((3, 1), (5, 1), (6, 1)), (2, 2, 2))[0]
    assert triangle == 2
    atomic(a.out, dict(route='typed_overlap_packing', independently_checked=checked,
                       impossible=impossible, immediate=zero,
                       naive_clamped_class_cap_errors=naive_disagrees,
                       triangle_threshold=triangle))


if __name__ == '__main__':
    main()
