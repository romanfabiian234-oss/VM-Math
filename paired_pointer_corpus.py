"""Load the sealed original paired corpus with verified training-only traces.

Do not provide a record's answer or trace to a model. Evaluation can pass only
the record's question (or tokens and visible quantity positions).
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from string import Formatter

from experiments.cpu_parallel.data.generate import ASK, BODY, FAMILIES, INDEX, NAMES
from learned_gsm_baseline import Q, UNK, separate, tokens
from learned_trace_planner import LIMIT, MENTIONS, OPS, WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE, COUNT


SPLITS = {
    "train": (9600, "5ae4df0c8eba9eeaa27e0c0bc658d6802ecabf850b4580b4cb8f311a637cac69"),
    "held": (4800, "493d7bf19b53bcab0c731ce7b9ba16bfb69becdc65c4971dc7491991ec1aad47"),
}
NUMERIC = "abcd"
NAMES_PATTERN = "|".join(re.escape(name) for pair in NAMES for name in pair)


def _body_pattern(template):
    parts = []
    for literal, field, spec, conversion in Formatter().parse(template):
        parts.append(re.escape(literal))
        if field is None:
            continue
        if spec or conversion:
            raise ValueError("unsupported original template formatter")
        value = r"[1-9][0-9]*" if field in NUMERIC else NAMES_PATTERN
        parts.append(f"(?P<{field}>{value})")
    return re.compile("".join(parts) + r" (?P<ask>.+)")


BODY_PATTERNS = tuple(tuple(_body_pattern(form) for form in forms) for forms in BODY)


def _plans(f, slots, constants):
    def action(op, lhs, rhs):
        return OPS[op], (lhs,), (rhs,)

    a, b = slots["a"], slots["b"]
    if f == 0:
        return ((action("add", a, b),),
                (action("sub", slots["c"], slots["d"]),))
    if f == 1:
        return ((action("mul", a, b),),
                (action("mul", slots["c"], slots["d"]),))
    if f == 2:
        product = action("mul", a, b)
        return ((product,), (product, action("add", CORE, slots["c"])))
    side_sum = action("add", a, b)
    if 2 in constants:
        perimeter = action("mul", CORE, MENTIONS + constants.index(2))
    else:
        perimeter = action("add", CORE, CORE)
    return ((action("mul", a, b),), (side_sum, perimeter))


def _execute(plan, quantity_values, constants):
    """Independent offline check against the sealed dataset answer."""
    bank = dict(enumerate(quantity_values))
    bank.update({MENTIONS + i: v for i, v in enumerate(constants)})
    for j, (op, lhs, rhs) in enumerate(plan):
        if len(lhs) != 1 or len(rhs) != 1:
            raise ValueError("expected single exact physical quantity pointers")
        u, v = bank[lhs[0]], bank[rhs[0]]
        if op == OPS["add"]:
            ans = u + v
        elif op == OPS["sub"]:
            ans = u - v
        elif op == OPS["mul"]:
            ans = u * v
        else:
            raise ValueError("unknown paired operation")
        bank[CORE + j] = ans
    return ans


def _decode_story(story, ids, constants, split, index):
    f = FAMILIES.index(story["family"])
    i, j = story["body_style"], story["question_style"]
    if type(i) is not int or type(j) is not int or not (0 <= i < 3 and 0 <= j < 3):
        raise ValueError("unsupported template style")
    if split != ("held" if (i + j) % 3 == 2 else "train"):
        raise ValueError("story assigned to the wrong original split")
    if len(story["queries"]) != 2:
        raise ValueError("expected exactly two queries per story")
    seen = set()
    output = []
    first_body = None
    for row in story["queries"]:
        text = row["question"]
        capture = BODY_PATTERNS[f][i].fullmatch(text)
        if capture is None:
            raise ValueError("question does not match the declared original body")
        body = text[:capture.start("ask") - 1]
        if first_body is not None and body != first_body:
            raise ValueError("queries do not share an identical story")
        first_body = body
        fields = capture.groupdict()
        pair = (fields.get("x"), fields.get("y"))
        if f < 2 and pair not in NAMES:
            raise ValueError("unexpected paired identities")
        asks = [t.format(**fields) for t in ASK[f][j]]
        goal = asks.index(fields["ask"])
        seen.add(goal)
        expected_keys = tuple(NUMERIC[k] for k in INDEX[f][i])
        ref = mentions(text, words=True)
        offsets = {span: k for k, (span, _) in enumerate(ref)}
        slots = {field: offsets[capture.span(field)] for field in expected_keys}
        # Exact mention offsets matter when operands repeat, or when the
        # purchase phrase "One order" contributes a non-operand mention.
        for field, ptr in slots.items():
            if ref[ptr][1] != int(fields[field]):
                raise ValueError("mis-grounded numeric pointer")
        _, answer = separate(row["answer"])
        trace = _plans(f, slots, constants)[goal]
        verified = _execute(trace, [v for _, v in ref], constants)
        if verified != Fraction(answer) or verified <= 0:
            raise ValueError("paired arithmetic certification failed")
        tok = [Q, *[ids.get(t, UNK) for t in tokens(text)]]
        pos = [1 + len(tokens(text[:s])) for (s, _), _ in ref]
        if not pos or max(pos) >= len(tok) or len(pos) > MENTIONS or len(tok) > WORDS or len(trace) >= LIMIT:
            raise ValueError("paired example exceeds pointer contract")
        output.append(((tok, pos, list(trace)),
                       dict(row, family=story["family"], body_style=i, question_style=j,
                            story_index=index, goal=goal)))
    if seen != {0, 1} or output[0][1]["answer"] == output[1][1]["answer"]:
        raise ValueError("degenerate paired goals")
    return output


def load(path, vocab, constants, split):
    """Load the canonical split from a directory or one explicitly named JSONL."""
    count, digest = SPLITS[split]
    path = Path(path)
    path = path / f"{split}.jsonl" if path.is_dir() else path
    if path.stat().st_size > 8_000_000:
        raise ValueError("paired corpus exceeds original size budget")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected original paired-corpus digest for {split}")
    lines = raw.splitlines()
    if len(lines) != count:
        raise ValueError("unexpected count in sealed paired corpus")
    ids = dict(vocab) if isinstance(vocab, dict) else {t: i for i, t in enumerate(vocab)}
    constants = tuple(Fraction(x) for x in constants)
    if len(constants) > COUNT:
        raise ValueError("too many constant positions")
    output = []
    shapes = Counter()
    for index, line in enumerate(lines):
        story = json.loads(line)
        shapes[story["family"], story["body_style"], story["question_style"]] += 1
        output.extend(_decode_story(story, ids, constants, split, index))
    if set(shapes.values()) != {400} or len(shapes) != count // 400:
        raise ValueError("unbalanced original structural families")
    return output
