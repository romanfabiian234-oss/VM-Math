"""New ordinary-looking contrast cases for the bounded text compiler."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter, process_time

from swap_text import solve
from swap_uncertainty import Action, origins


NAMES = ('Ada','Belle','Chen','Dora','Etta','Finn','Greta','Hugo','Iris','Juno')
UNSUPPORTED = (
    '"{a} and {b} swap cards," said the narrator.',
    '{a} and {b} swap cards only if {c} agrees.',
    '{a} and {b} do not necessarily keep their own cards.',
    '{a} and {b} give both cards to {c}.',
    'After a possible swap, {a} asked whether {b} kept a card.',
    '{a} and {b} swap cards. {c} takes one away.',
    '{a} may have traded with someone; {b} cannot recall.',
    '{a} and {b} put the plan to exchange tokens on hold.'
)


def run():
    rng = random.Random(365612)
    began, cpu = perf_counter(), process_time()
    all_scores = {}
    for mode in ('ungrounded', 'fixed_and_optional', 'shared_conditions', 'complemented_conditions'):
        scores = Counter(cases=0, correct_status=0, proved=0, ambiguous=0, unsupported=0,
                         independent_proves=0, wrong_proofs=0)
        for i in range(192):
            a,b,c,d = rng.sample(NAMES,4)
            names = (a,b,c,d)
            if mode == 'ungrounded':
                text = (UNSUPPORTED[i%len(UNSUPPORTED)].format(a=a,b=b,c=c),)
                schedules = None
            elif mode == 'fixed_and_optional':
                text = (f'{a} and {b} exchange their tokens.',f'{b} and {c} may swap cards.',
                        f'{c} and {d} keep their own tokens.')
                schedules = ((True,False,False),(True,True,False))
            elif mode == 'shared_conditions':
                text = (f'If flag k{i} is set, {a} and {b} swap cards.',
                        f'{b} and {a} exchange tokens if flag k{i} is set.')
                schedules = ((True,True),(False,False))
            else:
                text = (f'Unless flag q{i} is set, {a} and {b} exchange cards.',
                        f'{b} and {a} swap their tokens if flag q{i} is set.')
                schedules = ((True,False),(False,True))
            destination = (a,b,c,d)[i%4]
            got = solve(names, text, destination)
            scores['cases'] += 1
            scores[got.status] += 1
            if schedules is None:
                scores['correct_status'] += got.status == 'unsupported' and not got.candidates
                continue
            pairs = ((0,1),(1,2),(2,3)) if mode == 'fixed_and_optional' else ((0,1),(1,0))
            want = set()
            for bits in schedules:
                state = list(names)
                for (x,y), selected in zip(pairs,bits):
                    if selected:
                        state[x],state[y] = state[y],state[x]
                want.add(state[names.index(destination)])
            expected = 'proved' if len(want)==1 else 'ambiguous'
            scores['correct_status'] += got.status == expected and got.candidates == want
            scores['wrong_proofs'] += got.status=='proved' and (len(want)!=1 or got.candidates!=want)
            signs = tuple(next(iter(x)) if len(x)==1 else None for x in map(set, zip(*schedules)))
            independent = origins(len(names),tuple(Action(x,y,k) for (x,y),k in zip(pairs,signs)),
                                  names.index(destination))
            scores['independent_proves'] += len(independent)==1
        all_scores[mode] = dict(scores)
    return dict(panels=all_scores, wall_s=perf_counter()-began, cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    data = run()
    a.out.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    assert all(x['cases']==x['correct_status'] for x in data['panels'].values())
