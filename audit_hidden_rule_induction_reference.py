"""Independent offline exact reference for finite hidden-rule induction.

Never import into inference. A finite observation can certify a query answer
without identifying a unique generating rule; report those events separately.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json


@dataclass(frozen=True)
class AuditResult:
    status: str
    answer: int | None
    possible: tuple[int, ...]
    compatible_syntax: int
    compatible_behaviors: int


class FiniteVersionSpace:
    """Index distinct function behaviors by their full ordered domain outputs."""

    def __init__(self, domain, rules, reference):
        self.domain = tuple(domain)
        self.positions = {x: i for i, x in enumerate(self.domain)}
        if not self.domain or len(self.domain) != len(self.positions):
            raise ValueError("version space requires an injective finite domain ordering")
        self.signatures = {}
        self.behaviors = Counter()
        for identifier, rule in rules:
            if identifier in self.signatures:
                raise ValueError("duplicate grammar rule identity")
            signature = tuple(reference(rule, x) for x in self.domain)
            if any(type(y) is not int for y in signature):
                raise ValueError("expected bounded integral rule outputs")
            self.signatures[identifier] = signature
            self.behaviors[signature] += 1
        if not self.behaviors:
            raise ValueError("grammar is empty")

    def classification(self, demos, query):
        """Classify using facts and query only, not supplied label, rule or split."""
        q = self._index(query)
        facts = [(self._index(x), self._integer(y)) for x, y in demos]
        matching = [sig for sig in self.behaviors if all(sig[i] == y for i, y in facts)]
        outputs = tuple(sorted({sig[q] for sig in matching}))
        status = ("contradiction" if not outputs else "determined" if len(outputs) == 1
                  else "ambiguous")
        return AuditResult(status, outputs[0] if len(outputs) == 1 else None, outputs,
                           sum(self.behaviors[sig] for sig in matching), len(matching))

    @staticmethod
    def _integer(y):
        if type(y) is not int:
            raise ValueError("expected exact integer fact")
        return y

    def _index(self, x):
        if not isinstance(x, (list, tuple)) or any(type(e) is not int for e in x):
            raise ValueError("expected exact integer point")
        try:
            return self.positions[tuple(x)]
        except KeyError as exc:
            raise ValueError("point outside frozen domain") from exc

    def split_audit(self, train_ids, held_ids):
        """Check entire behavior vectors, not rule names or template IDs."""
        train = {self.signatures[i] for i in train_ids}
        held = {self.signatures[i] for i in held_ids}
        overlap = train & held
        digest = lambda x: sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()
        return {"train_distinct_behaviors": len(train), "held_distinct_behaviors": len(held),
                "overlap": len(overlap), "overlap_sha256": sorted(map(digest, overlap))}


def lattice(low, high, dimensions=3):
    if type(low) is not int or type(high) is not int or not -8 <= low < high <= 8 or dimensions != 3:
        raise ValueError("expected bounded three-dimensional integer lattice")
    return product(range(low, high + 1), repeat=dimensions)


def grammar():
    """Enumerate the announced grammar syntactically, before deduplication."""
    from itertools import permutations

    for i, j, k in permutations(range(3)):
        for op in ("+", "-"):
            if op == "+" and i > j:
                continue
            for rhs in ("zero", "third"):
                for compare in ("lt", "le", "eq"):
                    for accept, reject in permutations(range(8), 2):
                        rule = i, j, k, op, rhs, compare, accept, reject
                        yield rule, rule


def evaluate_rule(rule, point):
    i, j, k, op, rhs, cmp, left, right = rule
    a, b, c = point[i], point[j], point[k]
    x = a - b if op == "-" else a + b
    y = c if rhs == "third" else 0
    branch = (x < y if cmp == "lt" else x <= y if cmp == "le" else x == y)
    out = (a+c, a-c, b+c, b-c, b-a, c+1, 1-c, a-1)
    return out[left if branch else right]


def signature_bytes(out):
    return bytes(y + 7 for y in out)


def canonical_orbit(signature, domain):
    """Canonicalize coordinate relabelings without changing actual query inputs."""
    from itertools import permutations

    location = {point: i for i, point in enumerate(domain)}
    return min(signature_bytes(signature[location[tuple(p[i] for i in perm)]] for p in domain)
               for perm in permutations(range(3)))


def v1_reference():
    return FiniteVersionSpace(lattice(-2, 2), grammar(), evaluate_rule)


def public_episode(row):
    """Require exact finite points, and remove all labels and split metadata."""
    if not isinstance(row, dict) or "demos" not in row or "query" not in row:
        raise ValueError("episode must supply demos and query")
    demos, query = row["demos"], row["query"]
    if not isinstance(demos, (list, tuple)) or not 1 <= len(demos) <= 12:
        raise ValueError("expected bounded factual demo inventory")
    if any(not isinstance(d, (tuple, list)) or len(d) != 2 or type(d[1]) is not int
           or not -7 <= d[1] <= 7 for d in demos):
        raise ValueError("invalid demo shape or output")
    return demos, query


def orbit_partition(code):
    edge = sha256(code).digest()[0]
    return "dev" if edge < 53 else "train" if edge < 205 else "held"


def audit_rows(rows, reference=None):
    """Independent labels, plus optional comparison to metadata (never the input)."""
    if reference is None:
        reference = v1_reference()
    names = {"determined": "unique", "ambiguous": "ambiguous", "contradiction": "contradictory"}
    statuses = Counter()
    leakage = Counter()
    details = []
    recognized = {sha256(signature_bytes(k)).hexdigest()[:16]: k for k in reference.behaviors}
    if len(recognized) != len(reference.behaviors):
        raise ValueError("nonunique truncated behavior identity")
    for ix, row in enumerate(rows):
        demos, query = public_episode(row)
        r = reference.classification(demos, query)
        points = [reference._index(x) for x, _ in demos]
        leakage["query_in_demos"] += reference._index(query) in points
        leakage["duplicate_demo_point"] += len(set(points)) != len(points)
        statuses[r.status] += 1
        behavior_id = row.get("rule_id")
        if behavior_id is not None:
            if behavior_id not in recognized:
                raise ValueError("source behavior outside frozen grammar")
            sig = recognized[behavior_id]
            if any(sig[reference._index(x)] != y for x, y in demos):
                raise ValueError("source behavior cannot generate these demos")
        check = ((("status" not in row) or row["status"] in (r.status, names[r.status])) and
                 (("answer" not in row) or row["answer"] == r.answer) and
                 (("possible" not in row) or tuple(sorted(row["possible"])) == r.possible))
        details.append(dict(id=row.get("id", str(ix)), status=r.status, answer=r.answer,
                            possible=r.possible, compatible_syntax=r.compatible_syntax,
                            compatible_behaviors=r.compatible_behaviors, key_match=check))
    return dict(rows=len(details), statuses=dict(statuses), input_controls=dict(leakage),
                disagreements=sum(not d["key_match"] for d in details), details=details)


def audit_split(train, held, reference=None):
    """Compare full behavioral signatures and orbits, plus exact public episodes.

    Missing source metadata makes the comparison lower coverage, not a pass.
    Counterfactual contradictions need no unique source function.
    """
    reference = reference or v1_reference()
    lookup = {sha256(signature_bytes(x)).hexdigest()[:16]: x for x in reference.behaviors}
    def indexed(rows):
        behaviors = set()
        inputs = set()
        missing = 0
        for row in rows:
            demos, point = public_episode(row)
            # Demo order itself must not hide exact overlap.
            inputs.add((tuple(sorted((tuple(x), y) for x, y in demos)), tuple(point)))
            bid = row.get("rule_id")
            if bid is None:
                if row.get("status") not in ("contradictory", "contradiction"):
                    missing += 1
            else:
                behaviors.add(lookup[bid])
        return behaviors, inputs, missing
    t, a, tm = indexed(train)
    h, b, hm = indexed(held)
    to = {canonical_orbit(x, reference.domain) for x in t}
    ho = {canonical_orbit(x, reference.domain) for x in h}
    return dict(train_behaviors=len(t), held_behaviors=len(h), exact_behavior_overlap=len(t & h),
                orbit_overlap=len(to & ho), exact_episode_overlap=len(a & b),
                train_unlabeled_source=tm, held_unlabeled_source=hm,
                train_orbit_partitions=dict(Counter(map(orbit_partition, to))),
                held_orbit_partitions=dict(Counter(map(orbit_partition, ho))),
                partition_check_all=not (tm or hm))


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    p = ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--train", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    def load(path):
        xs = json.loads(path.read_bytes())
        return xs["rows"] if isinstance(xs, dict) else xs
    ref = v1_reference()
    rows = load(a.rows)
    result = audit_rows(rows, ref)
    if a.train:
        result["split"] = audit_split(load(a.train), rows, ref)
    result.update(domain_points=len(ref.domain), grammar_rules=len(ref.signatures),
                  distinct_behaviors=len(ref.behaviors))
    body = json.dumps(result, indent=2) + "\n"
    if a.out:
        with a.out.open("x") as handle:
            handle.write(body)
    else:
        print(body, end="")
