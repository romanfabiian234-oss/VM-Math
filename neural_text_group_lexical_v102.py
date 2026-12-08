"""V102: learned eligibility-only readout from raw lexical clause-to-question linkage."""
from hashlib import sha256

import torch
from torch import nn

from neural_text_digit_selection_v99 import Model as Base, collate as base_collate, number_strings, INTENTS, MAX_DIGIT_WIDTH
from neural_transfer_story import tokenize


ARMS = ("active", "control")
FEATURES = ("unigram_recall", "unigram_jaccard", "bigram_recall", "bigram_jaccard",
            "longest_question_fraction", "clause_word_fraction")
BOUNDARY = frozenset((".", "!", "?", ";", ":", ",", "\n"))


def _sets(words):
    one = {w for w in words if w.isalpha()}
    two = {(a, b) for a, b in zip(words, words[1:]) if a.isalpha() and b.isalpha()}
    return one, two


def _longest(left, right):
    longest = 0
    previous = [0] * (len(right) + 1)
    for a in left:
        next_row = [0] * (len(right) + 1)
        if a.isalpha():
            for j, b in enumerate(right, 1):
                if a == b:
                    streak = previous[j-1] + 1
                    next_row[j] = streak
                    longest = max(longest, streak)
        previous = next_row
    return longest


def _per_number(tokens, nums, question_start):
    body, question = tokens[:question_start], tokens[question_start:]
    q1, q2 = _sets(question)
    qwords = sum(w.isalpha() for w in question)
    body_words = sum(w.isalpha() for w in body)
    bounds = [-1] + [i for i, tok in enumerate(body) if tok in BOUNDARY] + [len(body)]
    out = []
    for pos in nums:
        if pos >= question_start:
            out.append((0.,) * len(FEATURES))
            continue
        left, right = next((i, j) for i, j in zip(bounds, bounds[1:]) if i < pos < j)
        clause = body[left+1:right]
        c1, c2 = _sets(clause)
        a, b = len(c1 & q1), len(c2 & q2)
        out.append((a/max(len(q1), 1), a/max(len(c1 | q1), 1),
                    b/max(len(q2), 1), b/max(len(c2 | q2), 1),
                    _longest(clause, question)/max(qwords, 1),
                    sum(w.isalpha() for w in clause)/max(body_words, 1)))
    return out


def collate(texts, arm="active"):
    """Same labels-free numeral inventories; control rotates lexical feature rows."""
    if arm not in ARMS:
        raise ValueError("unknown V102 lexical alignment arm")
    texts = list(texts)
    packet = base_collate(texts)
    features = torch.zeros((*packet["num_mask"].shape, len(FEATURES)), dtype=torch.float32)
    for i, text in enumerate(texts):
        tokens, nums, _, q0, _ = tokenize(text)
        n = len(nums)
        if n != int(packet["num_mask"][i].sum()) or nums != packet["num_pos"][i, :n].tolist():
            raise ValueError("physical lexical descriptor mismatch")
        rows = _per_number(tokens, nums, q0)
        if arm == "control" and n >= 2:
            key = "\x1f".join(tokens[:q0]).encode()
            shift = 1 + int.from_bytes(sha256(b"v102-clause-rotation\0" + key).digest()[:8], "big") % (n-1)
            rows = rows[shift:] + rows[:shift]
        if n:
            features[i, :n] = torch.tensor(rows)
    return dict(packet, lexical_features=features)


class Model(Base):
    def __init__(self, arm="active"):
        if arm not in ARMS:
            raise ValueError("unknown V102 lexical alignment arm")
        super().__init__()
        self.arm = arm
        self.lexical_projection = nn.Sequential(nn.Linear(len(FEATURES), 8), nn.Tanh(), nn.Linear(8, 1))
        self.lexical_gain = nn.Parameter(torch.zeros(()))

    def forward(self, *, lexical_features, **raw):
        mask = raw["num_mask"]
        if (lexical_features.shape != (*mask.shape, len(FEATURES))
                or not lexical_features.is_floating_point()
                or not torch.isfinite(lexical_features).all()
                or ((lexical_features < 0) | (lexical_features > 1)).any()):
            raise ValueError("invalid V102 lexical features")
        out = super().forward(**raw)
        lexical_features = lexical_features.to(dtype=self.lexical_projection[0].weight.dtype)
        delta = self.lexical_gain * self.lexical_projection(lexical_features).squeeze(-1)
        delta = delta.masked_fill(~mask, 0.)
        out["eligible_logits"] = (out["eligible_logits"] + delta).masked_fill(~mask, -1e9)
        return dict(out, lexical_delta=delta)
