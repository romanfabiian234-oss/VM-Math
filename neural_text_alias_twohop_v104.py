"""V104 generic lexical paths from question through an unnumbered clause."""
from collections import Counter
from hashlib import sha256
import math

import torch
from torch import nn

from neural_text_digit_selection_v99 import INTENTS, MAX_DIGIT_WIDTH, number_strings
from neural_text_group_lexical_v102 import (
    Model as Base, collate as base_collate, BOUNDARY, _sets,
)
from neural_transfer_story import tokenize


ARMS = ("active", "control")
FEATURES = ("max_unigram_product", "mean_unigram_product", "max_bigram_product",
            "mean_bigram_product", "max_mixed_product", "mean_mixed_product")


def _clauses(body):
    start = 0
    clauses = []
    places = {}
    for stop in [i for i, w in enumerate(body) if w in BOUNDARY] + [len(body)]:
        if stop > start:
            places.update((i, len(clauses)) for i in range(start, stop))
            clauses.append(body[start:stop])
        start = stop + 1
    return clauses, places


def _per_number(tokens, nums, q0):
    body, question = tokens[:q0], tokens[q0:]
    clauses, loc = _clauses(body)
    num_clauses = {loc[p] for p in nums if p < q0}
    middle = [i for i in range(len(clauses)) if i not in num_clauses]
    terms = [_sets(clause) for clause in clauses]
    q = _sets(question)
    dfs = [Counter(t for clause in terms for t in clause[k]) for k in (0, 1)]
    total = len(clauses)

    def similarity(a, b, k):
        # Stable sums even when PYTHONHASHSEED differs.
        def mass(xs):
            return sum(1 + math.log((1 + total)/(1 + dfs[k][t])) for t in sorted(xs))
        return mass(a & b)/max(mass(a | b), 1.)

    result = []
    for pos in nums:
        if pos >= q0 or not middle:
            result.append((0.,) * len(FEATURES))
            continue
        c = terms[loc[pos]]
        # Each hop must contribute endpoint-distinct evidence. A ubiquitous
        # question word that occurs in the numeral clause cannot link both legs.
        left = [q[k]-c[k] for k in (0, 1)]
        right = [c[k]-q[k] for k in (0, 1)]
        paths = [[], [], []]
        for i in middle:
            bridge = terms[i]
            l1,l2 = (similarity(left[k], bridge[k], k) for k in (0,1))
            r1,r2 = (similarity(right[k], bridge[k], k) for k in (0,1))
            paths[0].append(l1*r1)
            paths[1].append(l2*r2)
            paths[2].append((l1*r2+l2*r1)/2.)
        result.append(tuple(v for lane in paths for v in (max(lane),sum(lane)/len(lane))))
    return result


def collate(texts, arm="active"):
    if arm not in ARMS:
        raise ValueError("unknown V104 alignment arm")
    texts = list(texts)
    packet = base_collate(texts, "active")
    features = torch.zeros((*packet["num_mask"].shape, len(FEATURES)), dtype=torch.float32)
    for i, text in enumerate(texts):
        tokens, nums, _, q0, _ = tokenize(text)
        n = len(nums)
        if n != int(packet["num_mask"][i].sum()) or nums != packet["num_pos"][i, :n].tolist():
            raise ValueError("physical two-hop descriptor mismatch")
        rows = _per_number(tokens, nums, q0)
        if arm == "control" and n >= 2:
            key = "\x1f".join(tokens[:q0]).encode()
            shift = 1 + int.from_bytes(sha256(b"v104-twohop-rotation\0" + key).digest()[:8], "big") % (n-1)
            rows = rows[shift:] + rows[:shift]
        if n:
            features[i,:n] = torch.tensor(rows)
    return dict(packet, twohop_features=features)


class Model(Base):
    def __init__(self, arm="active"):
        if arm not in ARMS:
            raise ValueError("unknown V104 alignment arm")
        super().__init__("active")
        self.arm = arm
        self.twohop_projection = nn.Sequential(nn.Linear(len(FEATURES), 8, bias=False),
                                               nn.Tanh(), nn.Linear(8,1,bias=False))
        self.twohop_gain = nn.Parameter(torch.zeros(()))

    def forward(self, *, twohop_features, **raw):
        mask = raw["num_mask"]
        if (twohop_features.shape != (*mask.shape, len(FEATURES))
                or not twohop_features.is_floating_point()
                or not torch.isfinite(twohop_features).all()
                or ((twohop_features < 0) | (twohop_features > 1)).any()):
            raise ValueError("invalid V104 two-hop lexical features")
        out = super().forward(**raw)
        features = twohop_features.to(dtype=self.twohop_projection[0].weight.dtype)
        delta = (self.twohop_gain * self.twohop_projection(features).squeeze(-1)).masked_fill(~mask, 0.)
        out["eligible_logits"] = (out["eligible_logits"] + delta).masked_fill(~mask, -1e9)
        return dict(out, twohop_delta=delta)
