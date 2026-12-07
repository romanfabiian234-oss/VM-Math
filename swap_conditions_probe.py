"""Matched correlated/independent choices, with full-world validation."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from swap_conditions import ConditionalAction as Move, conditional_origins
from swap_uncertainty import Action, origins


def worlds(n, actions, target):
    # Enumerate global assignments, independently from reverse tracking.
    names = sorted({x.kind for x in actions if isinstance(x.kind, str)})
    indices = {name: i for i, name in enumerate(names)}
    extra = iter(range(len(names), len(actions) + len(names)))
    keys = [indices[x.kind] if isinstance(x.kind, str) else next(extra) if x.kind is None else None
            for x in actions]
    out = set()
    k = max((j+1 for j in keys if j is not None), default=0)
    for bits in product((False, True), repeat=k):
        state = list(range(n))
        for x, j in zip(actions, keys):
            if x.kind if j is None else bits[j]:
                state[x.a], state[x.b] = state[x.b], state[x.a]
        out.add(state[target])
    return frozenset(out)


def panel(seed, size, family):
    r = random.Random(seed)
    for _ in range(size):
        n = r.randrange(4, 10)
        dest = r.randrange(n)
        other = r.choice([x for x in range(n) if x != dest])
        if family == 'repeat':
            ops = (Move(dest, other, 'same'), Move(other, dest, 'same'))
        elif family == 'conjugate':
            tail = r.choice([x for x in range(n) if x not in (dest, other)])
            ops = (Move(dest, other, 'same'), Move(other, tail, True), Move(dest, tail, 'same'))
        elif family == 'crossing':
            ops = tuple(Move(*r.sample(range(n), 2), flag) for flag in ('v', 'w', 'v', 'w', None))
        else:
            ops = tuple(Move(*r.sample(range(n), 2), r.choice((False, True, None, 'u', 'v', 'w', 'z')))
                        for _ in range(r.randrange(5, 13)))
        yield n, ops, dest


def run():
    wall, cpu = perf_counter(), process_time()
    panels = {}
    for i, family in enumerate(('repeat', 'conjugate', 'crossing', 'mixed')):
        counts = Counter(cases=0, exact=0, restored=0, conditional_unique=0, relaxed_unique=0,
                         bounded_inexact=0, bounded_wrong=0, peak=0)
        for n, ops, dest in panel(886413+i*231, 160, family):
            truth = worlds(n, ops, dest)
            got = conditional_origins(n, ops, dest)
            bounded = conditional_origins(n, ops, dest, limit=1)
            relaxed = origins(n, tuple(Action(x.a,x.b,None if isinstance(x.kind,str) else x.kind)
                                       for x in ops), dest)
            counts['cases'] += 1
            counts['exact'] += got.exact and got.candidates == truth
            counts['restored'] += len(truth) == 1 < len(relaxed)
            counts['conditional_unique'] += got.determined is not None
            counts['relaxed_unique'] += len(relaxed) == 1
            counts['bounded_inexact'] += not bounded.exact
            counts['bounded_wrong'] += not truth <= bounded.candidates
            counts['peak'] = max(counts['peak'], got.peak_frontier)
        panels[family] = dict(counts)
    # 2**2048 assignments, but one short-lived flag at a time, proven pair cancellations.
    long_ops = tuple(Move(0, i % 12 + 1, str(i)) for i in range(2048) for _ in range(2))
    long_t = perf_counter()
    long = conditional_origins(13, long_ops, 0)
    long_data = dict(actions=len(long_ops), flags=2048, exact=long.exact, origin=long.determined,
                     peak=long.peak_frontier, transitions=long.transitions, wall_s=perf_counter()-long_t)
    return dict(panels=panels, long=long_data, wall_s=perf_counter()-wall, cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = run()
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    assert all(x['cases']==x['exact'] and x['bounded_wrong']==0 for x in data['panels'].values())
    assert data['long']['origin'] == 0 and data['long']['exact']
