"""Original TRAIN-only same-arithmetic V73 views with nonlocal decision links."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
import re

from vm_event_decision_role_data_v73 import (
    DIGIT, OPTIONS, training_rows as original_rows, validate_pair,
)

ROLE_NAMES = ("approved", "turned down", "queued for later")
ROSTER = tuple(permutations(range(3)))
NAMES = re.compile(r"\b(" + "|".join(OPTIONS) + r")\b")
QUESTIONS = (
    ("For the change that went ahead", "Had the discarded option run instead", "If only the queued trial ran"),
    ("Under the board's actual choice", "If the refusal had been reversed", "If the scheduled trial ran alone"),
    ("Following the action staff took", "Suppose only the vetoed idea went ahead", "Suppose only the pending test ran"),
)


def training_rows(seed, parents=216):
    base = original_rows(seed, parents)
    result = []
    for index, (left, right) in enumerate(zip(base[::2], base[1::2], strict=True)):
        sentences = left['body'].split('. ')
        if len(sentences) != 6 or DIGIT.search(sentences[0]):
            raise ValueError('unexpected original inventory shape')
        sentences[0] = "Each option starts from the same checkpoint"
        names = {}
        # Local annotations are obsolete and deliberately indicate the WRONG role.
        draft_shift = 1 + (index // 6) % 2
        for slot, role in enumerate(left['event_roles']):
            if role == -1:
                continue
            original = sentences[slot + 1]
            preamble, sep, effect = original.partition(': ')
            hits = NAMES.findall(preamble)
            if not sep or len(hits) != 1 or len(DIGIT.findall(effect)) != 1:
                raise ValueError('cannot prove name and effect extraction')
            name = hits[0]
            names[role] = name
            old = ROLE_NAMES[(role + draft_shift) % 3]
            # No actual decision status occurs in this numbered clause.
            sentences[slot + 1] = (
                f"{name} was draft-marked {old}: {effect}"
                if index % 2 == 0
                else f"Draft {name} ({old}): {effect}"
            )
        if sorted(names) != [0, 1, 2] or len(set(names.values())) != 3:
            raise ValueError('unique branch mentions required')
        order = ROSTER[(index % 6 + index // 6) % 6]
        final = [f'{names[role]} was {ROLE_NAMES[role]}' for role in order]
        roster = (
            " The final decision replaced the draft: " +
            '; '.join(final) + ". Only the approved option ran."
        )
        body = '. '.join(sentences).rstrip('.') + '.' + roster
        if DIGIT.findall(body) != DIGIT.findall(left['body']):
            raise ValueError('changed original physical numerals')
        twins = []
        for original in (left, right):
            row = deepcopy(original)
            label = row['goal_role']
            tail = original['question'].rsplit(', ', 1)[-1] if ', ' in original['question'] else original['question'].rsplit('. ', 1)[-1]
            if not tail.startswith('how many '):
                # V73's split always exposes the exact pure arithmetic query tail.
                raise ValueError('could not isolate exact outcome query')
            question = QUESTIONS[(index // 12) % 3][label] + ', ' + tail
            row.update(body=body, question=question, prompt=body+' '+question)
            row['provenance'].update(source='original_v76_v73_arithmetic_nonaligned_decision_rerender',
                                     draft_shift=draft_shift, final_role_roster_order=list(order))
            twins.append(row)
        validate_pair(*twins)
        result.extend(twins)
    if len({r['prompt'] for r in result}) != len(base):
        raise ValueError('re-rendered prompt collision')
    return result


def audit(seed, parents=216):
    base = original_rows(seed,parents)
    rows = training_rows(seed,parents)
    stable = ('id','parent','prefix_value','final_number_index','operation','prefix_is_left','depth',
              'expected','event_roles','goal_role')
    if any(any(a[k] != b[k] for k in stable) or DIGIT.findall(a['prompt']) != DIGIT.findall(b['prompt'])
           for a,b in zip(base,rows,strict=True)):
        raise AssertionError('typed evidence changed')
    return dict(seed=seed,rows=len(rows),parents=parents,
                obsolete_local_status_foil_count=parents*3,
                roster_orders=dict(Counter(''.join(map(str,r['provenance']['final_role_roster_order'])) for r in rows[::2])),
                draft_shifts=dict(Counter(r['provenance']['draft_shift'] for r in rows[::2])),
                hashes={name:sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                        for name,data in [('rows',rows),('stable_labels',[[r[k] for k in stable] for r in rows])]})
