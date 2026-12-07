"""Budgeted evidence selection on original synthetic definite-clause theories.

Missing evidence is never a certified unknown. This module works on complete
formal rules, not on automatically parsed language.
"""
from dataclasses import dataclass
import random
import numpy as np


@dataclass(frozen=True)
class Theory:
    facts: tuple
    rules: tuple
    query: tuple
    sign: int  # generator answer, used only to stratify evaluation


def make(seed, family, depth, decoys):
    if family not in {"chain", "fork", "braid"} or not 1 <= depth <= 16 or not 1 <= decoys <= 60:
        raise ValueError("invalid split parameters")
    rng = random.Random(seed)
    nodes = rng.sample(range(1, 100000), 700)
    nid = iter(nodes).__next__
    target = nid(), nid()
    sign = seed % 3 - 1
    head = target[sign < 0] if sign else nid()
    base = tuple(nid() for _ in range(1 if family == "chain" else 4))
    facts = list(base)
    rules, layer, far = [], base, base
    for i in range(depth):
        nxt = (head,) if i == depth-1 else tuple(nid() for _ in layer)
        for k, out in enumerate(nxt):
            if family == "chain":
                body = (layer[0],)
            elif family == "fork":
                body = layer if out == head else (layer[k],)
            else:
                body = tuple(sorted(set(layer[k:] + layer[:k]) if out == head
                                    else {layer[k], far[(k+i+1) % len(layer)]}))
            rules.append((body, out))
            # Tempting short route; its missing co-premise has no producer.
            lure, missing = nid(), nid()
            facts.append(lure)
            rules.append(((lure, missing), out))
        far, layer = layer, nxt
    for _ in range(decoys):
        left, right, out = nid(), nid(), nid()
        facts.extend((left, right))
        rules.extend((((left,), out), ((left, right), nid())))
        # Some distractor chains hit the other polarity but are not productive.
        if rng.random() < .35:
            rules.append(((out, nid()), target[sign >= 0]))
    rng.shuffle(facts)
    rng.shuffle(rules)
    return Theory(tuple(facts), tuple(rules), target, sign)


def closure(facts, rules):
    seen = set(facts)
    while True:
        before = len(seen)
        for body, head in rules:
            if all(parent in seen for parent in body):
                seen.add(head)
        if len(seen) == before:
            return seen


def essential(case):
    full = closure(case.facts, case.rules)
    goals = set(case.query) & full
    if not goals:
        return set()
    return {f for f in case.facts
            if goals - closure((x for x in case.facts if f != x), case.rules)}


def features(case):
    degree = {x: 0 for x in case.facts}
    unary = {x: 0 for x in case.facts}
    dist = dict.fromkeys(case.query, 0)
    for body, _ in case.rules:
        for x in body:
            if x in degree:
                degree[x] += 1
                unary[x] += len(body) == 1
    for _ in range(4):  # fixed budget; intentionally not a full backward closure
        prev = dist.copy()
        for body, head in case.rules:
            if head in prev:
                for x in body:
                    dist[x] = min(dist.get(x, 5), prev[head]+1)
    return np.array([[1, degree[x], unary[x], x in case.query,
                      *[dist.get(x) == h for h in range(1, 5)]]
                     for x in case.facts], dtype=np.float64)


def learn(cases, seed, cols):
    rng = np.random.default_rng(seed)
    blocks = [(features(c)[:, cols], np.array([f in essential(c) for f in c.facts]))
              for c in cases]
    x, y = (np.concatenate(arrays) for arrays in zip(*blocks))
    # Fit a tiny logistic ranker, reweighting the rare necessary evidence.
    w = rng.normal(0, .02, x.shape[1])
    importance = np.where(y, len(y) / max(1, 2*y.sum()), .5)
    for _ in range(120):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        w -= .4 * ((importance * (p-y)) @ x / len(y) + .001*w)
    return w


def chosen(case, scores, budget):
    return tuple(f for _, f in sorted(zip(scores, case.facts),
                                      key=lambda t: (-t[0], t[1]))[:budget])


def backward(case):
    """Unbounded syntactic backward relevance, no forward support knowledge."""
    relevant = set(case.query)
    while True:
        prev = len(relevant)
        for body, out in case.rules:
            if out in relevant:
                relevant.update(body)
        if len(relevant) == prev:
            return relevant


def productive(case):
    """Exact structural control, no labels. Count work rather than hiding its cost."""
    seen = set(case.facts)
    cost = 0
    while True:
        before = len(seen)
        for body, out in case.rules:
            cost += 1
            if all(p in seen for p in body):
                seen.add(out)
        if before == len(seen):
            break
    available = tuple((body, out) for body, out in case.rules if set(body) <= seen)
    pruned = Theory((), available, case.query, 0)
    return backward(pruned) & set(case.facts), cost


def witness(evidence, rules, goal):
    # Construct a topological witness from individually fired rules.
    known = set(evidence)
    fired = []
    while True:
        size = len(known)
        for i, (body, out) in enumerate(rules):
            if out not in known and all(p in known for p in body):
                fired.append(i)
                known.add(out)
                if out == goal:
                    return tuple(fired)
        if goal in known:
            return ()
        if size == len(known):
            return None


def replay(evidence, rules, goal, certificate):
    if certificate is None:
        return False
    seen = set(evidence)
    for i in certificate:
        if not isinstance(i, int) or not 0 <= i < len(rules):
            return False
        body, out = rules[i]
        if not set(body) <= seen or out in seen:
            return False
        seen.add(out)
    return goal in seen


def fact_antichains(case, budget, width):
    """Keep short incomparable premise sets; width cap may drop valid proofs.

    Fixed point terminates: insertion of a set replaces larger supersets or
    improves the lexicographically ranked width-limited list. Incompleteness
    under pruning is reported as no proposal, never as certified unknown.
    """
    from itertools import product

    if budget < 1 or width < 1:
        raise ValueError("positive budget and width required")
    known = {f: [frozenset((f,))] for f in case.facts}
    visits = 0
    def key(s):
        return len(s), tuple(sorted(s))
    while True:
        changed = False
        for body, out in case.rules:
            options = [known.get(f, ()) for f in body]
            if not all(options):
                continue
            for parts in product(*options):
                visits += 1
                s = frozenset().union(*parts)
                if len(s) > budget:
                    continue
                prior = known.get(out, [])
                if any(old <= s for old in prior):
                    continue
                nxt = sorted([old for old in prior if not s <= old]+[s], key=key)[:width]
                if prior != nxt:
                    known[out] = nxt
                    changed = True
        if not changed:
            break
    return {g: tuple(sorted(known[g][0])) for g in case.query if g in known}, visits


def sharing_case(seed, rounds, decoys):
    """Overlapping independent proofs are useful only as a coalition."""
    rng = random.Random(seed)
    nid = iter(rng.sample(range(1, 100000), 800)).__next__
    goals = nid(), nid()
    shared = (nid(), nid(), nid())
    facts = list(shared)
    rules = []
    leaves = []
    for _ in range(rounds):
        a, b, out = nid(), nid(), nid()
        facts.extend((a,b))
        rules.extend((((a,b), out), (shared, out)))
        leaves.append(out)
        # A cycle provides no way to create its own initial evidence.
        x = nid()
        rules.extend((((out,),x),((x,),out)))
    for _ in range(decoys):
        a,b = nid(),nid()
        facts.append(a)
        rules.append(((a,b), goals[1]))
    rules.append((tuple(leaves),goals[0]))
    rng.shuffle(rules)
    rng.shuffle(facts)
    return Theory(tuple(facts),tuple(rules),goals,1)


def focused_closure(case):
    """Exact goal answers with backward slice + indexed forward agenda.

    The statement is exact only because the complete theory is supplied.
    Returns present query polarities, total scanned rule edges, and number of
    retained rules, so slicing overhead is visible.
    """
    from collections import defaultdict, deque

    incoming = defaultdict(list)
    for i, (_, out) in enumerate(case.rules):
        incoming[out].append(i)
    relevant = set(case.query)
    frontier = deque(case.query)
    retained = set()
    while frontier:
        for rid in incoming[frontier.popleft()]:
            retained.add(rid)
            for a in case.rules[rid][0]:
                if a not in relevant:
                    frontier.append(a)
                    relevant.add(a)
    seen = set(case.facts) & relevant
    agenda = deque(seen)
    dependents = defaultdict(list)
    wait = {}
    for rid in retained:
        body,out = case.rules[rid]
        if not body and out not in seen:
            seen.add(out)
            agenda.append(out)
        for a in body:
            dependents[a].append(rid)
        wait[rid] = len(body)
    count = len(case.rules) + len(retained)
    while agenda:
        for rid in dependents[agenda.popleft()]:
            count += 1
            wait[rid] -= 1
            out = case.rules[rid][1]
            if wait[rid] == 0 and out not in seen:
                seen.add(out)
                agenda.append(out)
    return seen & set(case.query), count, len(retained)


def camouflage(case, seed, per_fact):
    """Match frequency of similar facts without changing a goal's proof."""
    rng = random.Random(seed)
    used = set(case.facts) | set(case.query)
    for body, out in case.rules:
        used.update(body)
        used.add(out)
    goal_body = {f: 0 for f in case.facts}
    for body, _ in case.rules:
        if len(body) == 1 and body[0] in goal_body:
            goal_body[body[0]] += 1
    # Degree is destabilized through sound but irrelevant unary conclusions.
    new = list(case.rules)
    max_hits = max(goal_body.values())
    for f, hits in goal_body.items():
        for _ in range(max_hits-hits+rng.randrange(per_fact)):
            fresh = rng.randrange(100000, 10000000)
            while fresh in used:
                fresh = rng.randrange(100000, 10000000)
            used.add(fresh)
            new.append(((f,),fresh))
    rng.shuffle(new)
    return Theory(case.facts, tuple(new), case.query, case.sign)
