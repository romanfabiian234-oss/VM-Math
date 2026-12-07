"""Exhaustive forward oracle and independent controlled families."""
from collections import Counter
from itertools import product
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from swap_uncertainty import Action, origins


def oracle(size, actions, target):
    out = set()
    unknowns = sum(x.kind is None for x in actions)
    for signs in product((False, True), repeat=unknowns):
        signs = iter(signs)
        state = list(range(size))
        for x in actions:
            if next(signs) if x.kind is None else x.kind:
                state[x.a], state[x.b] = state[x.b], state[x.a]
        out.add(state[target])
    return frozenset(out)


def panel(seed, mode, count):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(4, 12)
        target = rng.randrange(n)
        if mode == 'isolated':
            pool = [i for i in range(n) if i != target]
            actions = tuple(Action(*rng.sample(pool, 2), rng.choice((True, False, None)))
                            for _ in range(8))
        elif mode == 'trail':
            # Known terminal movement means uncertainty at a different location
            # can nevertheless affect the queried value.
            a, b = rng.sample([i for i in range(n) if i != target], 2)
            actions = (Action(a, b, None), Action(a, target, True))
        elif mode == 'independent-repeat':
            a = rng.choice([i for i in range(n) if i != target])
            actions = (Action(a, target, None), Action(a, target, None))
        else:
            actions = tuple(Action(*rng.sample(range(n), 2), rng.choice((True, False, None)))
                            for _ in range(rng.randint(4, 12)))
        yield n, actions, target


def run():
    start = process_time()
    wall = perf_counter()
    output = {}
    for index, mode in enumerate(('isolated', 'trail', 'independent-repeat', 'mixed')):
        scores = Counter(cases=0, exact_set=0, unique=0, abstain=0, guess_wrong_possible=0)
        for n, actions, target in panel(104721 + index * 771, mode, 240):
            answer = origins(n, actions, target)
            truth = oracle(n, actions, target)
            scores['cases'] += 1
            scores['exact_set'] += answer == truth
            scores['unique'] += len(answer) == 1
            scores['abstain'] += len(answer) != 1
            scores['guess_wrong_possible'] += len(truth) > 1
        output[mode] = dict(scores)
    return dict(panels=output, wall_s=perf_counter()-wall, cpu_s=process_time()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    payload = run()
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    assert all(x['cases'] == x['exact_set'] for x in payload['panels'].values())
