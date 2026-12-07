"""Conservative sentence compiler for a declared swap-only task language."""
from dataclasses import dataclass
import re

from swap_conditions import ConditionalAction, Literal, conditional_origins


PAIR = r"(?P<a>[A-Z][a-z]{1,23}) and (?P<b>[A-Z][a-z]{1,23})"
FLAG = r"(?P<flag>[a-z][a-z0-9]{0,15})"
SWAP = r"(?:swap (?:their )?(?:cards|tokens)|exchange (?:their )?(?:cards|tokens))"
UNKNOWN = re.compile(PAIR+r" (?:may swap (?:their )?(?:cards|tokens)|either trade cards or leave them as they are)\.")
NOOP = re.compile(PAIR+r" (?:keep their own (?:cards|tokens)|do not "+SWAP+r")\.")
DIRECT = re.compile(PAIR+r" "+SWAP+r"\.")
SIGN_FRONT = re.compile(r"(?P<prefix>If|Unless) flag "+FLAG+r" is set, "+PAIR+r" "+SWAP+r"\.")
SIGN_BACK = re.compile(PAIR+r" "+SWAP+r" (?P<prefix>if|unless) flag "+FLAG+r" is set\.")


@dataclass(frozen=True)
class TextResult:
    status: str
    candidates: frozenset[str]
    reason: str | None = None


def compile_move(text, indices):
    if not isinstance(text, str) or len(text) > 220:
        return None
    for pattern, kind in ((DIRECT, True), (NOOP, False), (UNKNOWN, None),
                          (SIGN_FRONT, 'signed'), (SIGN_BACK, 'signed')):
        m = pattern.fullmatch(text)
        if m:
            a, b = m['a'], m['b']
            if a == b or a not in indices or b not in indices:
                return None
            if kind == 'signed':
                kind = Literal(m['flag'], m['prefix'].lower() == 'if')
            return ConditionalAction(indices[a], indices[b], kind)
    return None


def solve(names: tuple[str, ...], sentences: tuple[str, ...], destination: str, *, limit=4096):
    """Return a proof only if every sentence has an explicitly supported meaning.

    'May swap' in this declared puzzle dialect means either a swap or no change,
    independently each time. Repeated flags denote time-invariant booleans.
    Unsupported prose is not assumed to change only the mentioned pair.
    """
    if len(names) > 64 or len(sentences) > 4096 or not all(
            isinstance(x,str) and re.fullmatch(r"[A-Z][a-z]{1,23}", x) for x in names):
        return TextResult('unsupported', frozenset(), 'outside dialect limits')
    indices = {x:i for i,x in enumerate(names)}
    if len(indices) != len(names) or destination not in indices:
        return TextResult('unsupported', frozenset(), 'invalid or duplicate names')
    moves = tuple(compile_move(s, indices) for s in sentences)
    if any(x is None for x in moves):
        return TextResult('unsupported', frozenset(), 'unknown event or binding')
    candidates = conditional_origins(len(names), moves, indices[destination], limit=limit)
    output = frozenset(names[i] for i in candidates.candidates)
    status = 'proved' if candidates.determined is not None else 'ambiguous' if candidates.exact else 'unresolved'
    return TextResult(status, output)
