"""Track optional swaps while honoring repeated Boolean conditions."""
from dataclasses import dataclass
from swap_uncertainty import Action, origins, validate


@dataclass(frozen=True)
class Literal:
    name: str
    when: bool = True


@dataclass(frozen=True)
class ConditionalAction:
    a: int
    b: int
    kind: bool | str | Literal | None


@dataclass(frozen=True)
class ConditionalResult:
    candidates: frozenset[int]
    exact: bool
    peak_frontier: int
    transitions: int

    @property
    def determined(self):
        # A singleton upper bound is sufficient: there is at least one world.
        return next(iter(self.candidates)) if len(self.candidates) == 1 else None


def conditional_origins(size, actions, target, *, limit=4096):
    """Strings name positive conditions; Literal can negate; None is independent.

    Follow one queried position backward. Remember a condition only between
    relevant decisions, forgetting it after its earliest chronological use.
    If the frontier exceeds limit, fall back to a sound independent superset.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("frontier limit must be a positive integer")
    relaxed = []
    first = {}
    literals = []
    for i, x in enumerate(actions):
        lit = Literal(x.kind) if isinstance(x.kind, str) else x.kind if isinstance(x.kind, Literal) else None
        literals.append(lit)
        if lit is not None:
            if not isinstance(lit.name, str) or not lit.name.strip() or type(lit.when) is not bool:
                raise ValueError("invalid condition")
            first.setdefault(lit.name, i)
            relaxed.append(Action(x.a, x.b, None))
        else:
            relaxed.append(x)
    validate(size, relaxed, target)
    frontier = {(target, frozenset())}
    peak = 1
    transitions = 0
    for i in range(len(actions)-1, -1, -1):
        a, b, kind = actions[i].a, actions[i].b, actions[i].kind
        advanced = set()
        lit = literals[i]
        named = lit is not None
        name = lit.name if named else None
        for slot, memory in frontier:
            other = b if slot == a else a if slot == b else slot
            active = (name, True) in memory if named else False
            bound = active or ((name, False) in memory if named else False)
            expire = named and first[name] == i
            kept = memory - {(name, active)} if expire and bound else memory
            if other == slot:
                advanced.add((slot, kept))
                transitions += 1
            elif named and bound:
                advanced.add((other if active == lit.when else slot, kept))
                transitions += 1
            elif kind is None or named:
                save = named and not expire
                advanced.add((slot, kept | {(name, not lit.when)} if save else kept))
                advanced.add((other, kept | {(name, lit.when)} if save else kept))
                transitions += 2
            else:
                advanced.add((other if kind else slot, kept))
                transitions += 1
            peak = max(peak, len(advanced))
            if len(advanced) > limit:
                return ConditionalResult(origins(size, tuple(relaxed), target), False, peak, transitions)
        frontier = advanced
    return ConditionalResult(frozenset(slot for slot, _ in frontier), True, peak, transitions)
