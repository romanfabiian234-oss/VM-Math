"""Set-valued reverse tracking for already grounded optional swaps."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    a: int
    b: int
    kind: bool | None  # true = swap, false = no-op, none = independently unknown


def validate(size, actions, target):
    if type(size) is not int or size < 1 or type(target) is not int or not 0 <= target < size:
        raise ValueError("invalid size or target")
    for a, b, kind in ((x.a, x.b, x.kind) for x in actions):
        if type(a) is not int or type(b) is not int or not 0 <= a < size or not 0 <= b < size or a == b:
            raise ValueError("invalid endpoints")
        if kind is not None and type(kind) is not bool:
            raise ValueError("kind must be true, false or None")


def origins(size: int, actions: tuple[Action, ...], target: int) -> frozenset[int]:
    """Exact under independent binary choices; no claims about unknown endpoints."""
    validate(size, actions, target)
    reachable = {target}
    for a, b, kind in ((x.a, x.b, x.kind) for x in reversed(actions)):
        if kind is None:
            if a in reachable or b in reachable:
                reachable.update((a, b))
        elif kind:
            has_a, has_b = a in reachable, b in reachable
            if has_a != has_b:
                reachable.symmetric_difference_update((a, b))
    return frozenset(reachable)
