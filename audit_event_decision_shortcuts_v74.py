"""Parent-block TRAIN-only baselines and design census. Never loads model/held."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random
import re
from pathlib import Path

from vm_event_decision_role_data_v73 import training_rows

WORD = re.compile(r'[a-z]+')
NUM = re.compile(r'[0-9]+')
CLAUSE = re.compile(r'[^.!?]+[.!?]?')
QUERY_CUES = (
    {'really', 'followed'},
    {'refused', 'shelved'},
    {'later', 'upcoming'},
)
BODY_CUES = (
    {'cleared', 'passed'},
    {'declined', 'refusal'},
    {'calendar', 'scheduled'},
)


def cue(text, lexicons):
    tokens = set(WORD.findall(text.lower()))
    hits = [i for i, lex in enumerate(lexicons) if tokens & lex]
    return hits[0] if len(hits) == 1 else None


def body_candidates(row):
    candidates = []
    for match in CLAUSE.finditer(row['body']):
        nums = list(NUM.finditer(match[0]))
        if len(nums) > 1:
            raise ValueError('number/statement segmentation not one-to-one')
        if nums:
            candidates.append(cue(match[0], BODY_CUES))
    if len(candidates) != len(row['event_roles']):
        raise ValueError('inventory length mismatch')
    return candidates


def explicit_prediction(row):
    status = cue(row['question'], QUERY_CUES)
    hits = [i for i, candidate in enumerate(body_candidates(row))
            if status is not None and candidate == status]
    return hits[0] if len(hits) == 1 else None


def majority(train, test, feature):
    grouped = defaultdict(Counter)
    overall = Counter()
    for row in train:
        position = row['final_number_index']
        grouped[feature(row)][position] += 1
        overall[position] += 1

    def choose(counts):
        return min(counts, key=lambda i: (-counts[i], i))

    return [choose(grouped.get(feature(r)) or overall) for r in test]


def score(rows, predictions):
    paired = defaultdict(list)
    correct = 0
    answered = 0
    for row, guess in zip(rows, predictions, strict=True):
        hit = guess == row['final_number_index']
        paired[row['parent']].append(hit)
        correct += hit
        answered += guess is not None
    if any(len(v) != 2 for v in paired.values()):
        raise ValueError('unpaired diagnostic rows')
    return dict(correct=correct, answered=answered, rows=len(rows),
                both=sum(all(v) for v in paired.values()), parents=len(paired))


def counts(rows, key):
    return dict(sorted(Counter(json.dumps(key(row),separators=(',',':')) for row in rows).items()))


def audit(seed):
    rows = training_rows(seed)
    parents = sorted({r['parent'] for r in rows})
    Random(f'vm-v74-parent-folds/{seed}').shuffle(parents)
    fold = {p:i % 6 for i,p in enumerate(parents)}
    baseline = {
        'global_physical_position': lambda r: None,
        'width_only': lambda r: len(r['event_roles']),
        'gold_operation_and_side_upper_probe': lambda r: (r['operation'], r['prefix_is_left']),
        'query_status_only': lambda r: cue(r['question'], QUERY_CUES),
        'exact_query_words_no_story': lambda r: tuple(WORD.findall(r['question'].lower())),
        'status_and_gold_op_upper_probe': lambda r: (cue(r['question'], QUERY_CUES),r['operation'],r['prefix_is_left']),
    }
    folds = []
    for i in range(6):
        train, test = ([r for r in rows if (fold[r['parent']] == i) == flag]
                       for flag in (False, True))
        assert not ({r['parent'] for r in train} & {r['parent'] for r in test})
        result = {k: score(test, majority(train, test, f)) for k, f in baseline.items()}
        result['explicit_status_to_number_in_its_clause'] = score(test, map(explicit_prediction, test))
        result['body_roles_baseline_always_accepted'] = score(
            test, [body_candidates(r).index(0) for r in test])
        folds.append(result)
    keys = list(folds[0])
    total = {method:{metric:sum(f[method][metric] for f in folds)
                     for metric in folds[0][method]} for method in keys}
    geometry = {k: counts(rows, fn) for k, fn in {
        'operation_side_and_width': lambda r: [r['operation'],r['prefix_is_left'],len(r['event_roles'])],
        'status_and_physical_target_position': lambda r: [r['goal_role'],r['final_number_index']],
        'operation_and_target_position': lambda r: [r['operation'],r['final_number_index']],
        'query_cue_status': lambda r: [cue(r['question'], QUERY_CUES),r['goal_role']],
        'prefix_pointer_layout': lambda r: sorted(r['provenance']['prefix_pointers']),
    }.items()}
    roles = [body_candidates(r) for r in rows[::2]]
    matches = sum(a == b for inferred, r in zip(roles, rows[::2], strict=True)
                  for a,b in zip(inferred,r['event_roles'],strict=True) if b != -1)
    return dict(seed=seed, folds=folds, aggregate=total, geometry=geometry,
                target_in_final_three=sum(r['final_number_index']>=2 for r in rows),
                body_event_role_matches=matches, number_of_body_events=3*len(parents),
                parent_split_sha256=sha256(json.dumps(fold,sort_keys=True).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out={'scope':'original_v73_generated_train_only', 'seeds':[audit(s) for s in (37,83)],
         'diagnostic_dictionary_not_an_inference_system':True}
    args.out.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')


if __name__ == '__main__':
    main()
