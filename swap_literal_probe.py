"""Independent forward worlds for signed Boolean conditions."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from swap_conditions import ConditionalAction as Move, Literal, conditional_origins


def forward(n, ops, target):
    names = sorted({x.kind.name for x in ops if isinstance(x.kind, Literal)})
    out = set()
    for bits in product((False, True), repeat=len(names)):
        scores = dict(zip(names, bits))
        state = list(range(n))
        for a,b,k in ((x.a,x.b,x.kind) for x in ops):
            do_swap = scores[k.name] == k.when if isinstance(k, Literal) else k
            if do_swap:
                state[a], state[b] = state[b], state[a]
        out.add(state[target])
    return frozenset(out)


def run():
    rng = random.Random(6291393)
    begin, cpu = perf_counter(), process_time()
    report = {}
    for mode in ('paired', 'alternating', 'mixed'):
        row = Counter(cases=0, exact=0, unique=0, wrong_ignoring_polarity=0,
                      false_certainty_ignoring_polarity=0)
        for _ in range(240):
            n = rng.randrange(3,14)
            dest = rng.randrange(n)
            a = rng.choice([j for j in range(n) if j != dest])
            b = rng.choice([j for j in range(n) if j not in (a,dest)])
            if mode == 'paired':
                ops = (Move(dest,a,Literal('p')), Move(a,dest,Literal('p', False)))
            elif mode == 'alternating':
                ops = (Move(dest,a,Literal('p',False)), Move(dest,b,Literal('p')),
                       Move(dest,a,Literal('p')), Move(dest,b,Literal('p',False)))
            else:
                ops = tuple(Move(*rng.sample(range(n),2), rng.choice((True, False,
                                Literal('p'), Literal('p',False), Literal('q'), Literal('q',False),
                                Literal('r'), Literal('r',False)))) for _ in range(rng.randrange(4,20)))
            want = forward(n, ops, dest)
            got = conditional_origins(n, ops, dest)
            flat = conditional_origins(n, tuple(Move(x.a,x.b,x.kind.name if isinstance(x.kind,Literal)
                                                    else x.kind) for x in ops), dest)
            row['cases'] += 1
            row['exact'] += got.exact and got.candidates == want
            row['unique'] += got.determined is not None
            row['wrong_ignoring_polarity'] += flat.candidates != want
            row['false_certainty_ignoring_polarity'] += flat.determined is not None and flat.candidates != want
        report[mode] = dict(row)
    return dict(panels=report, wall_s=perf_counter()-begin, cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    data = run()
    a.out.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in data['panels'].values())
